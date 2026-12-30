//! OpenMM force-field XML writer.
use crate::io::Sink;

use std::collections::{BTreeSet, HashMap};

mod custom;
mod impropers;
mod residues;

use crate::core::unit_factors::{KCAL_ANGSTROM2_TO_KJ_NM2, KCAL_TO_KJ, NM_TO_ANGSTROM};
use crate::ff::forcefield::{ForceField, Style};
use crate::ff::ir::CMAP_GRID;
use crate::ff::ir::CombiningRule;
use crate::ff::ir::Params;
use crate::ff::ir::torsion::{
    CharmmForm, Class2Form, PeriodicForm, RyckaertBellemansForm, SignedCosineForm,
};
use crate::ff::ir::{OneFour, has_own_one_four};
use crate::ff::style_registry::Registry;
use crate::ff::style_registry::torsion_series;
use crate::io::openmm_xml::geometric_mixing;
use crate::io::openmm_xml::reader::{HARMONIC_IMPROPER_ABS, HARMONIC_IMPROPER_SIGNED};
use crate::io::writer::{ForceFieldWriteError, ForceFieldWriter, put_text};

/// Writer for OpenMM `<ForceField>` XML.
///
/// `precision`: decimals per number; `None` (the default) writes each number
/// in the shortest form that reads back to the same `f64`. Expression
/// styles are looked up in the force field's registry
/// ([`ForceField::registry`](crate::ff::forcefield::ForceField::registry)).
///
/// The inverse of [`OpenmmXmlReader`](crate::io::openmm_xml::OpenmmXmlReader).
///
/// The schema is OpenMM's, and so are the units and factors: lengths in
/// **nm**, energies in **kJ/mol**, angles and phases in **radians**, harmonic
/// bonds and angles as `½k(x − x0)²`. The force-field IR follows LAMMPS's
/// definitions (`real`: Å, kcal/mol, degrees, un-halved `K`), so every value
/// is converted at this boundary, the exact inverse of the reader's table:
///
/// | IR | OpenMM |
/// |---|---|
/// | `bond harmonic` | `<HarmonicBondForce>`, `k` × 2 × 418.4, `r0` ÷ 10 |
/// | `angle harmonic` | `<HarmonicAngleForce>`, `k` × 2 × 4.184, degrees → radians |
/// | `angle charmm` | the angle row above plus `<AmoebaUreyBradleyForce><UreyBradley k d>`, `k = k_ub` × 418.4 (OpenMM doubles it into a bond), `d = r_ub` ÷ 10 |
/// | `dihedral periodic`, `charmm` (`w = 0`), `harmonic` (`k[1 + d cos nφ]`: phase 0° / 180°), `class2` (`k[1 − cos(nφ − φₙ)]`: phase φₙ + 180°) | `<PeriodicTorsionForce><Proper>`, one term per term, `k` × 4.184 |
/// | `dihedral multi/harmonic`, `nharmonic` (N ≤ 6), `opls` | `<RBTorsionForce><Proper c0..c5>`, `Cₙ = (−1)ⁿ Aₙ₊₁` × 4.184 (OPLS through its series), constant included |
/// | `improper periodic` | `<PeriodicTorsionForce><Improper>`, stored `(i, j, k, l)` (centre `k`) written `class1 = k, class2 = i, class3 = j, class4 = l`: OpenMM prices `(c2, c3, c1, c4)`. [`write_system`](Self::write_system) writes a frame's own impropers instead, each in the order of its row |
/// | `improper harmonic` | `<CustomTorsionForce energy="k*(theta-theta0)^2">` (every `chi0 = 0`, CHARMM's form) or `"k*(abs(theta)-theta0)^2"`, `<Improper>` in the stored order (`charmm` ordering prices it as written), `k` × 4.184 |
/// | `cmap charmm` | `<CMAPTorsionForce>`, OpenMM `(i, j)` = molrs `[(i + N/2) mod N][(j + N/2) mod N]` × 4.184; identical grids share one `<Map>` |
/// | `pair lj/cut` (no cross rows) + a Coulomb style | `<NonbondedForce>`; `geometric` mixing adds foyer's `combining_rule` on the root and the `<Script>` that makes OpenMM's `createSystem` mix geometrically (`geometric_mixing`: OpenMM ignores the attribute) |
/// | `pair lj/charmm`, or `lj/cut` (`arithmetic`) with cross rows | `<LennardJonesForce>` (`sigma14` / `epsilon14`, cross rows as `<NBFixPair>`) beside a `<NonbondedForce>` holding the charges at `epsilon = 0` |
///
/// `special_bonds` `[0, 0, s]` is `coulomb14scale` / `lj14scale`; charges are
/// the atom types' `charge` (none at all: `<UseAttributeFromResidue
/// name="charge"/>`). An explicitly stated Coulomb constant different from
/// OpenMM's own is preserved by scaling charges and exception products when
/// OpenMM builds its native force. Placeholder atom types (`type_ = "*"`, the
/// reader's class stand-ins) are not written; the reader makes them again.
/// A type without a `class` (a prmtop's, a LAMMPS file's) is written as its
/// own class, which OpenMM requires of every `<Type>`. An endpoint is written
/// `class{n}` when it is an atom class (or no atom type names it), `type{n}` when it is the name of a type of another class,
/// and `""` is OpenMM's wildcard.
///
/// The Coulomb style (`coul/cut`, `coul/charmm` or the long-range
/// `coul/long/pme`) is written as the charges alone: how OpenMM sums them —
/// `NoCutoff`, a cutoff, `Ewald`, `PME` — and every cutoff and switch are
/// `createSystem` arguments (`nonbondedMethod`, `nonbondedCutoff`,
/// `ewaldErrorTolerance`, `switchDistance`), chosen when the `System` is
/// built, as LAMMPS's `kspace_style` and GROMACS's `.mdp` `coulombtype` are.
///
/// # Refusals
///
/// What OpenMM's tags cannot hold is an `Err` naming it, never a silent
/// approximation or a skipped style:
///
/// - a style of any category outside the table that has no expression
///   (`dihedral mmff_torsion`, …); a style outside the table **with** an
///   expression — registered (`bond morse`, `angle class2`, `improper
///   cvff`, a style registered at run time) or not (an instance's own
///   `expression`) — is written as its category's `Custom*Force`, its
///   expression rewritten to OpenMM's units and its parameters in the IR's
///   (`xml/custom.rs`: `CustomBondForce`, `CustomAngleForce`,
///   `CustomTorsionForce`, `CustomNonbondedForce`, and a `<Script>`-built
///   `CustomCompoundBondForce` for a compound category), or refused by name
///   where that has no exact form;
/// - a `dihedral charmm` type with `w ≠ 0` (OpenMM has no per-dihedral 1-4
///   weight), an `nharmonic` past N = 6, a harmonic improper with a wildcard
///   endpoint (OpenMM then re-orders it), a CMAP of odd size;
/// - `special_bonds` other than `[0, 0, s]` beside a `lj/*` or `coul/*` style
///   of the table (an expression pair style takes any); a `lj/cut` `mixing` of
///   `sixthpower`, or `geometric` with cross rows; a `lj/charmm` mixing other
///   than `arithmetic`; a cross row with 1-4 parameters of its own (OpenMM
///   prices an NBFIX 1-4 pair with the NBFIX row); a `lj/charmm` with
///   `one_four = "regular"` (LAMMPS's semantics) whose types have their own
///   1-4 parameters at a non-zero 1-4 weight (OpenMM would use them);
/// - a Coulomb style with `dielectric ≠ 1` or `delta ≠ 0`; a `coul/long/pme`
///   stating its Ewald parameters (`alpha`, `order`, `grid_*`: OpenMM's PME
///   takes them from `createSystem`'s `ewaldErrorTolerance`, or the built
///   `NonbondedForce`); charges beside no Coulomb style; charges on some
///   types and not others;
/// - two types OpenMM's generator would match on the same labels (bonds,
///   angles, propers and crossterms either way round, impropers by their
///   centre and the other three in any order) with other parameters — a
///   proper's periodic and RB forms included, since OpenMM would add both;
///   the same row twice is written once;
/// - a shifted or non-12-6 `lj/cut` (`shift`, `n`, `m`);
/// - a force field declared in units other than `real`.
///
/// # Whole-FF serialization, not coefficient writing
///
/// molrs has two kinds of force-field writer. This one is **whole-FF
/// serialization**: it writes every type the [`ForceField`] holds, as a
/// force-field file, and takes no type labels. **Coefficient writing**
/// ([`LammpsForcefieldWriter`](crate::io::lammps::LammpsForcefieldWriter), LAMMPS only) answers "which coefficients
/// does this system's data file need" and is keyed by the system's
/// `TypeLabels`.
#[derive(Debug, Clone, Default)]
pub struct OpenmmXmlWriter {
    pub precision: Option<usize>,
}

impl OpenmmXmlWriter {
    /// The writer, each number in the shortest form that reads back to the
    /// same float.
    pub fn new() -> Self {
        Self::default()
    }

    /// Write each number with `precision` decimals (`None`: the shortest form
    /// that reads back to the same float).
    pub fn with_precision(mut self, precision: Option<usize>) -> Self {
        self.precision = precision;
        self
    }

    fn fmt_f(&self, v: f64) -> String {
        match self.precision {
            Some(p) => format!("{:.*}", p, v),
            None => format!("{v:?}"),
        }
    }
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

/// How each endpoint label is spelled: `class{n}` or `type{n}`.
struct Endpoints {
    /// Real atom types whose class is another label, and that no type has
    /// as its class.
    typed: BTreeSet<String>,
}

impl Endpoints {
    fn new(ff: &ForceField) -> Self {
        let mut classes = BTreeSet::new();
        let mut names = Vec::new();
        for t in ff.get_types("atom") {
            if t.params.get("type_").and_then(|v| v.as_text()) == Some("*") {
                continue;
            }
            // OpenMM requires a class: a type without one is its own.
            let class = t
                .params
                .get("class")
                .and_then(|v| v.as_text())
                .unwrap_or(&t.name);
            classes.insert(class.to_owned());
            if class != t.name.as_str() {
                names.push(t.name.clone());
            }
        }
        let typed = names.into_iter().filter(|n| !classes.contains(n)).collect();
        Self { typed }
    }

    /// ` class1="…" class2="…"` (or `type{n}` per endpoint).
    fn attrs(&self, labels: &[&str]) -> String {
        self.keys(labels)
            .into_iter()
            .map(|(key, label)| format!(" {key}=\"{}\"", esc(&label)))
            .collect()
    }

    /// `(class{n} | type{n}, label)` per endpoint.
    fn keys(&self, labels: &[&str]) -> Vec<(String, String)> {
        labels
            .iter()
            .enumerate()
            .map(|(n, label)| {
                let key = if !label.is_empty() && self.typed.contains(*label) {
                    "type"
                } else {
                    "class"
                };
                (format!("{key}{}", n + 1), (*label).to_owned())
            })
            .collect()
    }
}

/// `Err` naming a style of `category` this writer has no OpenMM form for
/// ([`IrError::NoEngineForm`](crate::ff::ir::IrError::NoEngineForm)).
fn refuse(style: &Style, why: &str) -> ForceFieldWriteError {
    let why = if why.is_empty() {
        "it has no tag of OpenMM's ForceField XML"
    } else {
        why
    };
    crate::ff::ir::Engine::OpenmmXml
        .refuse(style.category(), style.name(), why)
        .into()
}

fn need(p: &Params, key: &str, what: &str) -> Result<f64, String> {
    p.get(key)
        .and_then(|v| v.as_num())
        .ok_or_else(|| format!("{what}: missing `{key}`"))
}

/// Where the per-atom charges of `<NonbondedForce>` (and of a charged
/// `<CustomNonbondedForce>`) come from.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
enum Charges {
    /// The atom types' `charge`; with none at all, the residue templates'
    /// (`write_str`: a force field alone, its templates written elsewhere).
    #[default]
    Types,
    /// The atom types' `charge`, which every type must then carry: the
    /// residue templates hold none (a frame without a `charge` column).
    TypesOnly,
    /// The residue templates' (the frame's `charge` column); `nonzero` when
    /// any is.
    Residues { nonzero: bool },
}

/// Sections of the output, in OpenMM's usual order.
#[derive(Default)]
struct Out {
    /// Where the charges come from (set before anything is written).
    charges: Charges,
    bonds: String,
    angles: String,
    urey_bradley: String,
    periodic: String,
    rb: String,
    custom: Vec<(f64, String)>,
    cmap_maps: Vec<Vec<f64>>,
    cmap_rows: String,
    /// Expression styles' `Custom*Force` elements, whole.
    custom_forces: Vec<String>,
    /// `<Script>`s (compound terms), as Python.
    scripts: Vec<String>,
    /// The custom forces' global parameters: one value per name.
    globals: HashMap<String, f64>,
    /// The rows written, by OpenMM generator family and the labels it
    /// matches on: (type name, parameters as written).
    seen: HashMap<(String, Vec<String>), (String, String)>,
}

/// Labels OpenMM matches either way round, as one key.
fn either_way(labels: &[&str]) -> Vec<String> {
    let fwd: Vec<String> = labels.iter().map(|l| (*l).to_owned()).collect();
    let rev: Vec<String> = fwd.iter().rev().cloned().collect();
    fwd.min(rev)
}

/// An improper's labels as OpenMM matches them: the centre, then the other
/// three in any order.
fn centre_first(centre: &str, others: [&str; 3]) -> Vec<String> {
    let mut rest: Vec<String> = others.iter().map(|l| (*l).to_owned()).collect();
    rest.sort();
    std::iter::once(centre.to_owned()).chain(rest).collect()
}

impl Out {
    /// Whether the row of type `name` (parameters `body`) is to be written:
    /// once per `family` and `key` — OpenMM's generator takes the first row
    /// that matches, so a second row on the same labels is a restatement
    /// (skipped) or a conflict (refused).
    fn admit(
        &mut self,
        family: &str,
        key: Vec<String>,
        name: &str,
        body: &str,
    ) -> Result<bool, ForceFieldWriteError> {
        match self.seen.get(&(family.to_owned(), key.clone())) {
            None => {
                self.seen
                    .insert((family.to_owned(), key), (name.to_owned(), body.to_owned()));
                Ok(true)
            }
            Some((_, written)) if written == body => Ok(false),
            Some((other, _)) => Err(format!(
                "{family} types '{other}' and '{name}' are on the same labels {key:?} with \
                 other parameters: OpenMM's generator would price every such {family} with \
                 the first"
            )
            .into()),
        }
    }
}

impl OpenmmXmlWriter {
    fn bonded(
        &self,
        ff: &ForceField,
        reg: &Registry,
        ends: &Endpoints,
        out: &mut Out,
        // The frame's own rows are written in the place of the style's.
        bound_periodic_impropers: bool,
    ) -> Result<(), ForceFieldWriteError> {
        for style in ff.styles() {
            if bound_periodic_impropers
                && style.category() == "improper"
                && style.name() == "periodic"
            {
                continue;
            }
            let native = match (style.category(), style.name()) {
                ("bond", name) => name == "harmonic",
                ("angle", name) => matches!(name, "harmonic" | "charmm"),
                // A torsion of the form family writes as periodic or RB terms.
                ("dihedral", name) => {
                    matches!(name, "periodic" | "charmm" | "harmonic" | "class2")
                        || reg
                            .form("dihedral", name)
                            .is_some_and(|f| f.family == crate::ff::ir::torsion::FAMILY)
                }
                ("improper", name) => matches!(name, "periodic" | "harmonic"),
                ("cmap", name) => name == "charmm",
                ("atom" | "pair", _) => true,
                _ => false,
            };
            if !native {
                custom::bonded(self, reg, style, ends, out)?;
                continue;
            }
            let types = style.defs().types();
            match style.category() {
                "bond" => {
                    for t in types {
                        let what = format!("bond harmonic {}", t.name);
                        // LAMMPS K (kcal/mol/Å²) → OpenMM ½k, k = 2K (kJ/mol/nm²).
                        let k = 2.0 * need(&t.params, "k", &what)? * KCAL_ANGSTROM2_TO_KJ_NM2.get();
                        let r0 = need(&t.params, "r0", &what)? / NM_TO_ANGSTROM.get();
                        let body =
                            format!(" length=\"{}\" k=\"{}\"", self.fmt_f(r0), self.fmt_f(k));
                        let key = either_way(&[&t.endpoints[0], &t.endpoints[1]]);
                        if out.admit("Bond", key, &t.name, &body)? {
                            out.bonds.push_str(&format!(
                                "    <Bond{}{body}/>\n",
                                ends.attrs(&[&t.endpoints[0], &t.endpoints[1]])
                            ));
                        }
                    }
                }
                "angle" => {
                    let ub = style.name() == "charmm";
                    for t in types {
                        let what = format!("angle {} {}", style.name(), t.name);
                        let labels = [t.endpoints[0].as_str(), &t.endpoints[1], &t.endpoints[2]];
                        let k = 2.0 * need(&t.params, "k", &what)? * KCAL_TO_KJ.get();
                        let theta0 = need(&t.params, "theta0", &what)?.to_radians();
                        let body =
                            format!(" angle=\"{}\" k=\"{}\"", self.fmt_f(theta0), self.fmt_f(k));
                        let ub_body = if ub {
                            format!(
                                " k_ub=\"{:?}\" r_ub=\"{:?}\"",
                                t.params.get("k_ub").and_then(|v| v.as_num()),
                                t.params.get("r_ub").and_then(|v| v.as_num())
                            )
                        } else {
                            String::new()
                        };
                        if !out.admit(
                            "Angle",
                            either_way(&labels),
                            &t.name,
                            &format!("{body}{ub_body}"),
                        )? {
                            continue;
                        }
                        out.angles
                            .push_str(&format!("    <Angle{}{body}/>\n", ends.attrs(&labels)));
                        if ub {
                            if labels.iter().any(|l| l.is_empty()) {
                                return Err(format!(
                                    "{what}: OpenMM's Urey-Bradley row matches no wildcard"
                                )
                                .into());
                            }
                            // OpenMM adds a bond of force constant 2k: k = K_ub.
                            let k_ub =
                                need(&t.params, "k_ub", &what)? * KCAL_ANGSTROM2_TO_KJ_NM2.get();
                            let d = need(&t.params, "r_ub", &what)? / NM_TO_ANGSTROM.get();
                            out.urey_bradley.push_str(&format!(
                                "    <UreyBradley{} k=\"{}\" d=\"{}\"/>\n",
                                ends.attrs(&labels),
                                self.fmt_f(k_ub),
                                self.fmt_f(d)
                            ));
                        }
                    }
                }
                "dihedral" => {
                    for t in types {
                        let labels = [
                            t.endpoints[0].as_str(),
                            &t.endpoints[1],
                            &t.endpoints[2],
                            &t.endpoints[3],
                        ];
                        self.dihedral(
                            reg,
                            style,
                            &t.name,
                            &t.params,
                            (&ends.attrs(&labels), either_way(&labels)),
                            out,
                        )?;
                    }
                }
                "improper" => {
                    for t in types {
                        let what = format!("improper {} {}", style.name(), t.name);
                        match style.name() {
                            "periodic" => {
                                let (k, n, phase) = (
                                    need(&t.params, "k", &what)?,
                                    need(&t.params, "periodicity", &what)?,
                                    t.params
                                        .get("phase")
                                        .and_then(|v| v.as_num())
                                        .unwrap_or(0.0),
                                );
                                // OpenMM prices (c2, c3, c1, c4); stored (i, j, k, l).
                                let body = self.periodic_term(1, k, n, phase);
                                let key = centre_first(
                                    &t.endpoints[2],
                                    [&t.endpoints[0], &t.endpoints[1], &t.endpoints[3]],
                                );
                                if out.admit("Improper", key, &t.name, &body)? {
                                    out.periodic.push_str(&format!(
                                        "    <Improper{}{body}/>\n",
                                        ends.attrs(&[
                                            &t.endpoints[2],
                                            &t.endpoints[0],
                                            &t.endpoints[1],
                                            &t.endpoints[3]
                                        ])
                                    ));
                                }
                            }
                            "harmonic" => {
                                let labels = [
                                    t.endpoints[0].as_str(),
                                    &t.endpoints[1],
                                    &t.endpoints[2],
                                    &t.endpoints[3],
                                ];
                                if labels.iter().any(|l| l.is_empty()) {
                                    return Err(format!(
                                        "{what}: a wildcard endpoint makes OpenMM re-order the \
                                         improper, so it would price another dihedral"
                                    )
                                    .into());
                                }
                                let k = need(&t.params, "k", &what)? * KCAL_TO_KJ.get();
                                let chi0 = t
                                    .params
                                    .get("chi0")
                                    .and_then(|v| v.as_num())
                                    .unwrap_or(0.0)
                                    .to_radians();
                                let body = format!(
                                    " k=\"{}\" theta0=\"{}\"",
                                    self.fmt_f(k),
                                    self.fmt_f(chi0)
                                );
                                let key = centre_first(
                                    &t.endpoints[0],
                                    [&t.endpoints[1], &t.endpoints[2], &t.endpoints[3]],
                                );
                                if out.admit("Improper", key, &t.name, &body)? {
                                    out.custom.push((
                                        chi0,
                                        format!("    <Improper{}{body}/>\n", ends.attrs(&labels)),
                                    ));
                                }
                            }
                            _ => unreachable!("a native improper style"),
                        }
                    }
                }
                "cmap" => {
                    for t in types {
                        let grid = t
                            .params
                            .get(CMAP_GRID)
                            .and_then(|v| v.as_array())
                            .ok_or_else(|| {
                                format!("cmap charmm {}: missing its `{CMAP_GRID}` array", t.name)
                            })?;
                        let shape = grid.shape();
                        let n = shape[0];
                        if shape.len() != 2 || shape[1] != n || !n.is_multiple_of(2) || n < 2 {
                            return Err(format!(
                                "cmap charmm {}: grid of shape {shape:?}; OpenMM's map (origin \
                                 0) needs an even N×N grid to hold molrs's (origin −180°)",
                                t.name
                            )
                            .into());
                        }
                        let mut values = vec![0.0; n * n];
                        for j in 0..n {
                            for i in 0..n {
                                values[i + n * j] =
                                    grid[[(i + n / 2) % n, (j + n / 2) % n]] * KCAL_TO_KJ.get();
                            }
                        }
                        let labels = [
                            t.endpoints[0].as_str(),
                            &t.endpoints[1],
                            &t.endpoints[2],
                            &t.endpoints[3],
                            &t.endpoints[4],
                        ];
                        let body = format!("{values:?}");
                        if !out.admit("Torsion", either_way(&labels), &t.name, &body)? {
                            continue;
                        }
                        let index = match out.cmap_maps.iter().position(|m| *m == values) {
                            Some(i) => i,
                            None => {
                                out.cmap_maps.push(values);
                                out.cmap_maps.len() - 1
                            }
                        };
                        out.cmap_rows.push_str(&format!(
                            "    <Torsion map=\"{index}\"{}/>\n",
                            ends.attrs(&[
                                &t.endpoints[0],
                                &t.endpoints[1],
                                &t.endpoints[2],
                                &t.endpoints[3],
                                &t.endpoints[4]
                            ])
                        ));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn periodic_term(&self, m: usize, k: f64, n: f64, phase_deg: f64) -> String {
        format!(
            " periodicity{m}=\"{}\" phase{m}=\"{}\" k{m}=\"{}\"",
            n,
            self.fmt_f(phase_deg.to_radians()),
            self.fmt_f(k * KCAL_TO_KJ.get())
        )
    }

    /// One dihedral type: OpenMM's periodic terms when the style is a sum of
    /// `k[1 + cos(nφ − γ)]` terms (constant included), RB otherwise.
    fn dihedral(
        &self,
        reg: &Registry,
        style: &Style,
        name: &str,
        p: &Params,
        (attrs, key): (&str, Vec<String>),
        out: &mut Out,
    ) -> Result<(), ForceFieldWriteError> {
        let what = format!("dihedral {} {name}", style.name());
        let refused = |e: crate::ff::ir::torsion::TorsionRefusal| format!("{what}: {e}");
        let terms: Option<Vec<(f64, f64, f64)>> = match style.name() {
            "periodic" => Some(
                PeriodicForm::from_params(p)
                    .map_err(refused)?
                    .terms
                    .iter()
                    .map(|t| (t.k, t.periodicity, t.phase))
                    .collect(),
            ),
            "charmm" => {
                let f = CharmmForm::from_params(p).map_err(refused)?;
                if f.w != 0.0 {
                    return Err(
                        format!("{what}: the 1-4 weight w = {} has no OpenMM form", f.w).into(),
                    );
                }
                Some(vec![(f.term.k, f.term.periodicity, f.term.phase)])
            }
            // k[1 + d cos nφ] = k[1 + cos(nφ − γ)], γ = 0° (d = 1) or 180° (d = −1).
            "harmonic" => {
                let f = SignedCosineForm::from_params("dihedral harmonic", p).map_err(refused)?;
                let phase = match f.sign {
                    1.0 => 0.0,
                    -1.0 => 180.0,
                    d => return Err(format!("{what}: sign d = {d} is not ±1").into()),
                };
                Some(vec![(f.k, f.periodicity, phase)])
            }
            // k[1 − cos(nφ − φₙ)] = k[1 + cos(nφ − φₙ − 180°)].
            "class2" => {
                let f = Class2Form::from_params(p);
                Some(
                    f.k.iter()
                        .zip(&f.phi)
                        .enumerate()
                        .filter(|(_, (k, _))| **k != 0.0)
                        .map(|(i, (&k, &phi))| (k, (i + 1) as f64, phi + 180.0))
                        .collect(),
                )
            }
            _ => None,
        };
        if let Some(terms) = terms {
            let mut body = String::new();
            if terms.is_empty() {
                body.push_str(&self.periodic_term(1, 0.0, 1.0, 0.0));
            }
            for (m, (k, n, phase)) in terms.iter().enumerate() {
                body.push_str(&self.periodic_term(m + 1, *k, *n, *phase));
            }
            if out.admit("Proper", key, name, &body)? {
                out.periodic
                    .push_str(&format!("    <Proper{attrs}{body}/>\n"));
            }
            return Ok(());
        }
        // Every other torsion form, through its form codec: RB holds
        // Σₙ₌₀⁵ Cₙ cosⁿ(φ − 180°), constant included.
        let series = torsion_series(reg, "dihedral", style.name(), style.params(), p)?;
        let rb = RyckaertBellemansForm::from_series(&series)
            .map_err(|e| format!("{what}: no RBTorsionForce form: {e}"))?;
        let mut body = String::new();
        for (n, c) in rb.c.iter().enumerate() {
            body.push_str(&format!(" c{n}=\"{}\"", self.fmt_f(c * KCAL_TO_KJ.get())));
        }
        if out.admit("Proper", key, name, &body)? {
            out.rb.push_str(&format!("    <Proper{attrs}{body}/>\n"));
        }
        Ok(())
    }

    /// `<NonbondedForce>` and, when the van der Waals needs it,
    /// `<LennardJonesForce>`; also the root's `combining_rule`.
    fn nonbonded(
        &self,
        ff: &ForceField,
        reg: &Registry,
        sections: &mut Out,
    ) -> Result<(String, Option<&'static str>), ForceFieldWriteError> {
        let mut lj_style: Option<&Style> = None;
        let mut coul_style: Option<&Style> = None;
        // Expression pair styles: their `CustomNonbondedForce`s.
        let mut custom_xml = String::new();
        for style in ff.get_styles("pair") {
            match style.name() {
                "lj/cut" | "lj/charmm" => {
                    let p = style.params();
                    if p.get("shift")
                        .and_then(|v| v.as_num())
                        .is_some_and(|v| v != 0.0)
                        || p.get("n")
                            .and_then(|v| v.as_num())
                            .is_some_and(|v| v != 12.0)
                        || p.get("m")
                            .and_then(|v| v.as_num())
                            .is_some_and(|v| v != 6.0)
                    {
                        return Err(refuse(
                            style,
                            "OpenMM's Lennard-Jones is the unshifted 12-6 (shift, n, m)",
                        ));
                    }
                    if let Some(other) = lj_style {
                        return Err(format!(
                            "pair styles `{}` and `{}`: OpenMM holds one Lennard-Jones table",
                            other.name(),
                            style.name()
                        )
                        .into());
                    }
                    lj_style = Some(style);
                }
                "coul/cut" | "coul/charmm" | "coul/long/pme" => {
                    if coul_style.is_some() {
                        return Err("two Coulomb pair styles".into());
                    }
                    let p = style.params();
                    if let Some(key) = EWALD_PARAMS.into_iter().find(|k| p.get(k).is_some()) {
                        return Err(refuse(
                            style,
                            &format!(
                                "it states its Ewald '{key}', which OpenMM's XML has no place \
                                 for: the long-range method and its accuracy are createSystem \
                                 arguments (nonbondedMethod=PME, ewaldErrorTolerance)"
                            ),
                        ));
                    }
                    if p.get("dielectric")
                        .and_then(|v| v.as_num())
                        .is_some_and(|d| d != 1.0)
                    {
                        return Err(refuse(style, "OpenMM's Coulomb has no dielectric"));
                    }
                    if p.get("delta")
                        .and_then(|v| v.as_num())
                        .is_some_and(|d| d != 0.0)
                    {
                        return Err(refuse(style, "a buffered Coulomb (delta ≠ 0)"));
                    }
                    if let Some(value) = p.get("coulomb").and_then(|v| v.as_num()) {
                        if !value.is_finite() || value < 0.0 {
                            return Err(refuse(
                                style,
                                "its Coulomb prefactor must be finite and nonnegative",
                            ));
                        }
                        if value != crate::core::constants::openmm_coulomb_real() {
                            sections
                                .scripts
                                .push(super::coulomb_prefactor::script(value));
                        }
                    }
                    coul_style = Some(style);
                }
                _ => custom_xml.push_str(&custom::pair(self, reg, ff, style, sections)?),
            }
        }

        // Charges, per real atom type.
        let atoms: Vec<_> = ff
            .get_types("atom")
            .into_iter()
            .filter(|t| t.params.get("type_").and_then(|v| v.as_text()) != Some("*"))
            .collect();
        // From the residue templates, the types' charges are not written.
        let charge_of: HashMap<&str, f64> = if let Charges::Residues { nonzero } = sections.charges
        {
            if coul_style.is_none() && nonzero {
                return Err(
                    "the frame's atoms carry charges and the force field has no Coulomb pair \
                     style; OpenMM's NonbondedForce always prices charges"
                        .into(),
                );
            }
            HashMap::new()
        } else {
            let charged = atoms
                .iter()
                .filter(|t| t.params.get("charge").is_some())
                .count();
            if charged != 0 && charged != atoms.len() {
                return Err(
                    "some atom types carry a charge and some do not: OpenMM takes every charge \
                     from <NonbondedForce> or every one from the residue templates"
                        .into(),
                );
            }
            atoms
                .iter()
                .filter_map(|t| {
                    t.params
                        .get("charge")
                        .and_then(|v| v.as_num())
                        .map(|q| (t.name.as_str(), q))
                })
                .collect()
        };
        if coul_style.is_none() && charge_of.values().any(|&q| q != 0.0) {
            return Err(
                "atom types carry charges and the force field has no Coulomb pair style; \
                 OpenMM's NonbondedForce always prices charges"
                    .into(),
            );
        }
        if lj_style.is_none() && coul_style.is_none() {
            return Ok((custom_xml, None));
        }

        let sb = ff.required_special_bonds()?;
        if sb.lj[0] != 0.0 || sb.lj[1] != 0.0 || sb.coul[0] != 0.0 || sb.coul[1] != 0.0 {
            return Err(format!(
                "special_bonds lj {:?} coul {:?}: OpenMM excludes 1-2 and 1-3 pairs and \
                 scales only 1-4",
                sb.lj, sb.coul
            )
            .into());
        }
        let (lj14, coul14) = (sb.lj_14(), sb.coul_14());

        // The van der Waals: per-type rows and cross rows.
        let mut own: Vec<(&str, &Params)> = Vec::new();
        let mut cross: Vec<(&str, &str, &Params)> = Vec::new();
        if let Some(style) = lj_style {
            for t in style.defs().types() {
                if t.endpoints[0] == t.endpoints[1] {
                    own.push((&t.endpoints[0], &t.params));
                } else {
                    cross.push((&t.endpoints[0], &t.endpoints[1], &t.params));
                }
            }
        }
        let mixing = |style: &Style| -> Result<CombiningRule, ForceFieldWriteError> {
            match style.params().get("mixing").and_then(|v| v.as_text()) {
                Some(m) => Ok(CombiningRule::parse(m)?),
                None => Err(refuse(
                    style,
                    "it mixes its per-type rows and states no `mixing` rule (arithmetic | geometric | sixthpower)",
                )),
            }
        };
        let (use_lj_force, combining_rule) = match lj_style {
            None => (false, None),
            Some(style) if style.name() == "lj/charmm" => {
                if mixing(style)? != CombiningRule::Arithmetic {
                    return Err(refuse(style, "OpenMM's LennardJonesForce mixes arithmetic"));
                }
                if OneFour::of(style.params())? == OneFour::Regular
                    && lj14 != 0.0
                    && own.iter().any(|(_, p)| has_own_one_four(p))
                {
                    return Err(refuse(
                        style,
                        "its types carry epsilon14/sigma14 under one_four = \"regular\" \
                         (1-4 pairs at the regular epsilon/sigma, LAMMPS's semantics), which \
                         OpenMM's LennardJonesForce would replace by the 1-4 parameters",
                    ));
                }
                (true, None)
            }
            Some(style) => match (mixing(style)?, cross.is_empty()) {
                (CombiningRule::Arithmetic, true) => (false, None),
                (CombiningRule::Arithmetic, false) => (true, None),
                (CombiningRule::Geometric, true) => (false, Some("geometric")),
                (rule, _) => {
                    return Err(refuse(
                        style,
                        &format!(
                            "mixing {rule:?}{}: OpenMM mixes arithmetic (geometric is \
                             written as a script over the per-type rows, without cross rows)",
                            if cross.is_empty() {
                                ""
                            } else {
                                " with cross rows"
                            }
                        ),
                    ));
                }
            },
        };

        let lj_of = |p: &Params, what: &str| -> Result<(f64, f64), ForceFieldWriteError> {
            Ok((
                need(p, "sigma", what)? / NM_TO_ANGSTROM.get(),
                need(p, "epsilon", what)? * KCAL_TO_KJ.get(),
            ))
        };
        // Every type the NonbondedForce needs a row for.
        let mut nb_types: Vec<&str> = own.iter().map(|(t, _)| *t).collect();
        if lj_style.is_none() {
            nb_types = atoms.iter().map(|t| t.name.as_str()).collect();
        }

        let mut out = format!(
            "  <NonbondedForce coulomb14scale=\"{}\" lj14scale=\"{}\" \
             useDispersionCorrection=\"False\">\n",
            self.fmt_f(coul14),
            self.fmt_f(lj14)
        );
        if charge_of.is_empty() {
            if sections.charges == Charges::TypesOnly {
                return Err(NO_CHARGES.into());
            }
            out.push_str("    <UseAttributeFromResidue name=\"charge\"/>\n");
        }
        for ty in &nb_types {
            let charge = charge_of
                .get(ty)
                .map(|q| format!(" charge=\"{}\"", self.fmt_f(*q)))
                .unwrap_or_default();
            let (sigma, epsilon) = if use_lj_force || lj_style.is_none() {
                (1.0, 0.0)
            } else {
                let p = own.iter().find(|(t, _)| t == ty).unwrap().1;
                lj_of(p, &format!("pair {ty}"))?
            };
            out.push_str(&format!(
                "    <Atom type=\"{}\"{charge} sigma=\"{}\" epsilon=\"{}\"/>\n",
                esc(ty),
                self.fmt_f(sigma),
                self.fmt_f(epsilon)
            ));
        }
        out.push_str("  </NonbondedForce>\n");

        if use_lj_force {
            out.push_str(&format!(
                "  <LennardJonesForce lj14scale=\"{}\" useDispersionCorrection=\"False\">\n",
                self.fmt_f(lj14)
            ));
            for (ty, p) in &own {
                let what = format!("pair {ty}");
                let (sigma, epsilon) = lj_of(p, &what)?;
                let mut row = format!(
                    "    <Atom type=\"{}\" sigma=\"{}\" epsilon=\"{}\"",
                    esc(ty),
                    self.fmt_f(sigma),
                    self.fmt_f(epsilon)
                );
                if has_own_one_four(p) {
                    let s14 = p
                        .get("sigma14")
                        .and_then(|v| v.as_num())
                        .unwrap_or(sigma * NM_TO_ANGSTROM.get())
                        / NM_TO_ANGSTROM.get();
                    let e14 = p
                        .get("epsilon14")
                        .and_then(|v| v.as_num())
                        .unwrap_or(epsilon / KCAL_TO_KJ.get())
                        * KCAL_TO_KJ.get();
                    row.push_str(&format!(
                        " sigma14=\"{}\" epsilon14=\"{}\"",
                        self.fmt_f(s14),
                        self.fmt_f(e14)
                    ));
                }
                row.push_str("/>\n");
                out.push_str(&row);
            }
            for (a, b, p) in &cross {
                let what = format!("pair {a}-{b}");
                if has_own_one_four(p) {
                    return Err(format!(
                        "{what}: a cross row with 1-4 parameters of its own; OpenMM prices an \
                         NBFIX 1-4 pair with the NBFIX row"
                    )
                    .into());
                }
                let (sigma, epsilon) = lj_of(p, &what)?;
                out.push_str(&format!(
                    "    <NBFixPair type1=\"{}\" type2=\"{}\" sigma=\"{}\" epsilon=\"{}\"/>\n",
                    esc(a),
                    esc(b),
                    self.fmt_f(sigma),
                    self.fmt_f(epsilon)
                ));
            }
            out.push_str("  </LennardJonesForce>\n");
        }
        out.push_str(&custom_xml);
        Ok((out, combining_rule))
    }
}

/// The Ewald parameters a `coul/long/pme` may state: run settings OpenMM's
/// XML has no place for.
const EWALD_PARAMS: [&str; 5] = ["alpha", "order", "grid_x", "grid_y", "grid_z"];

/// Refuse a numeric parameter of a bonded or pair type row its style's spec
/// does not declare: no attribute holds it, so writing would drop it. The
/// keys that price nothing (an annotation, an estimate's provenance) pass
/// ([`StyleSpec::undeclared_param`](crate::ff::ir::StyleSpec::undeclared_param)),
/// as they do in every engine writer. Atom types carry the writer's own
/// attributes and are not checked here.
fn refuse_undeclared_params(ff: &ForceField, reg: &Registry) -> Result<(), String> {
    for style in ff.styles().iter().filter(|s| s.category() != "atom") {
        let Some((spec, _)) = reg.style(style.category(), style.name()) else {
            continue;
        };
        for (name, _, params) in style.type_rows() {
            if let Some(key) = spec.undeclared_param(params) {
                return Err(format!(
                    "{} {} type '{name}': parameter `{key}` has no OpenMM attribute",
                    style.category(),
                    style.name()
                ));
            }
        }
    }
    Ok(())
}

/// The refusal of a system whose charges are nowhere.
const NO_CHARGES: &str = "the frame has no charge column and the force field's atom types carry \
                          no charges: OpenMM needs the charges from one or the other";

impl OpenmmXmlWriter {
    /// Write `ff` and the residue templates of the typed `frame`: a force
    /// field OpenMM's `ForceField(xml).createSystem(pdb.topology)` builds a
    /// `System` from, for the PDB [`write_pdb`](crate::io::write_pdb) writes
    /// of the same frame.
    ///
    /// The force field is written as [`write`](ForceFieldWriter::write)
    /// writes it, plus `<Residues>`:
    ///
    /// - **Residues** are the ones OpenMM reads from that PDB: runs of
    ///   consecutive atoms with the same chain, residue number, insertion
    ///   code and residue name, as the PDB writer labels them
    ///   ([`write_pdb`](crate::io::write_pdb)). With no `res_id` column, each
    ///   bonded molecule (a connected component of `bonds`) is one residue,
    ///   named `MOL`.
    /// - Each **distinct residue** (same name, atom names, types, charges
    ///   and bonds) is one `<Residue>`: an `<Atom name type charge>` per
    ///   atom, named as the PDB names it (the frame's `name`, else the
    ///   element numbered within the residue: `C1`, `C2`, `H1`, …), a
    ///   `<Bond>` per `bonds` row inside it and an `<ExternalBond>` per row
    ///   leaving it. A later residue of the same name with other content is
    ///   named `<name>_2`, `<name>_3`, … (OpenMM matches by element and bond
    ///   graph, not by name).
    /// - **Charges** are the frame's `charge` column, on the templates, with
    ///   `<UseAttributeFromResidue name="charge"/>`, as GROMACS's
    ///   `[ atoms ]` holds the frame's charges: the types' own charges are
    ///   then not written. With no `charge` column, the types' charges are
    ///   written, and every type must carry one.
    /// - **Periodic impropers** of a frame with a typed `impropers` block are
    ///   written from its rows, not from the force field's: each is priced
    ///   over its atoms in the row's order, wherever the centre is. Where
    ///   OpenMM would choose the order of two outer atoms itself, a
    ///   `<Script>` adds the torsions atom by atom, and `createSystem` then
    ///   takes the frame's topology only.
    /// - **Elements**: OpenMM matches a residue to a template by element, so
    ///   every atom type the frame uses is written with an `element`: its
    ///   own, else the frame's `element` of its atoms.
    ///
    /// # Errors
    ///
    /// Every error of [`write`](ForceFieldWriter::write), and: a
    /// frame without an `atoms` block, a string `type` or `element` column;
    /// an `impropers` row of a type the force field does not define;
    /// an atom type the force field does not define; atoms of one type with
    /// different elements, or an element other than the type's own; a
    /// `bonds` row naming an atom past the frame; two atoms of one residue
    /// with the same name (OpenMM refuses such a template); no charges in
    /// the frame or on the types; frame charges with no Coulomb style; and
    /// special pairs `createSystem` would not build (a `pairs` block that is
    /// not exactly the 1-2, 1-3 and 1-4 pairs of the bonds, or carries a
    /// per-pair override), which the document has no form for.
    ///
    /// Two residues with the same elements and bonds but different types or
    /// charges (one molecule typed or charged two ways) are written as two
    /// templates, which OpenMM's matching cannot choose between:
    /// `createSystem` raises "Multiple non-identical matching templates"
    /// unless its `residueTemplates` argument names one per residue.
    pub fn write_system<'a>(
        &self,
        sink: impl Into<Sink<'a>>,
        ff: &ForceField,
        frame: &molrs::core::Frame,
    ) -> Result<(), ForceFieldWriteError> {
        crate::io::lammps::refuse_inexpressible_pairs(frame)?;
        let templates = residues::Templates::of(self, ff, frame)?;
        put_text(sink.into(), &self.render(ff, Some(&templates))?)
    }

    /// The document: the force field, and the residue templates of a frame.
    fn render(
        &self,
        ff: &ForceField,
        system: Option<&residues::Templates>,
    ) -> Result<String, ForceFieldWriteError> {
        if let Some(units) = ff.units()
            && units != "real"
        {
            return Err(format!(
                "force field units '{units}': the OpenMM XML writer converts from real units \
                 (Å, kcal/mol)"
            )
            .into());
        }
        ff.require_uncoupled("OpenMM XML", None)?;
        let ends = Endpoints::new(ff);
        let mut sections = Out {
            charges: system.map_or(Charges::Types, |t| t.charges),
            ..Out::default()
        };
        let (nonbonded, combining_rule) = ff.registry().with(|reg| {
            refuse_undeclared_params(ff, reg)?;
            self.bonded(
                ff,
                reg,
                &ends,
                &mut sections,
                system.is_some_and(|t| t.impropers.is_some()),
            )?;
            self.nonbonded(ff, reg, &mut sections)
        })?;
        if combining_rule == Some("geometric") {
            // OpenMM ignores the attribute: the script applies it.
            sections.scripts.push(geometric_mixing::SCRIPT.to_owned());
        }

        let mut out = String::from("<?xml version='1.0' encoding='utf-8'?>\n");
        out.push_str(&format!(
            "<ForceField name=\"{}\"{}>\n",
            esc(if ff.name.is_empty() {
                "MolPy"
            } else {
                &ff.name
            }),
            combining_rule
                .map(|r| format!(" combining_rule=\"{r}\""))
                .unwrap_or_default()
        ));

        // AtomTypes (the reader's class placeholders are not types).
        let mut atoms_xml = String::new();
        let mut sorted: Vec<_> = ff
            .get_types("atom")
            .into_iter()
            .filter(|t| t.params.get("type_").and_then(|v| v.as_text()) != Some("*"))
            .collect();
        sorted.sort_by(|a, b| a.name.cmp(&b.name));
        for t in sorted {
            let mut attrs = vec![format!("name=\"{}\"", esc(&t.name))];
            if t.params.get("class").and_then(|v| v.as_text()).is_none() {
                // OpenMM requires a class: a type without one is its own.
                attrs.push(format!("class=\"{}\"", esc(&t.name)));
            }
            for (xml_key, key) in [
                ("class", "class"),
                ("element", "element"),
                ("mass", "mass"),
                ("def", "smarts"),
                ("desc", "desc"),
                ("doi", "doi"),
                ("overrides", "overrides"),
            ] {
                if let Some(v) = t.params.get(key).and_then(|v| v.as_text()) {
                    attrs.push(format!("{xml_key}=\"{}\"", esc(v)));
                } else if let Some(v) = t.params.get(key).and_then(|v| v.as_num()) {
                    attrs.push(format!("{xml_key}=\"{}\"", self.fmt_f(v)));
                } else if let Some(e) = system
                    .filter(|_| key == "element")
                    .and_then(|s| s.elements.get(&t.name))
                {
                    // OpenMM matches residues by element: the frame's.
                    attrs.push(format!("{xml_key}=\"{}\"", esc(e)));
                }
            }
            atoms_xml.push_str(&format!("    <Type {}/>\n", attrs.join(" ")));
        }
        let mut section = |tag: &str, head: &str, body: &str| {
            if !body.is_empty() {
                out.push_str(&format!("  <{tag}{head}>\n{body}  </{tag}>\n"));
            }
        };
        section("AtomTypes", "", &atoms_xml);
        if let Some(t) = system {
            section("Residues", "", &t.xml);
        }
        section("HarmonicBondForce", "", &sections.bonds);
        section("HarmonicAngleForce", "", &sections.angles);
        section("AmoebaUreyBradleyForce", "", &sections.urey_bradley);
        section("PeriodicTorsionForce", "", &sections.periodic);
        if let Some(bound) = system.and_then(|s| s.impropers.as_ref()) {
            section("PeriodicTorsionForce", " ordering=\"amber\"", &bound.amber);
            section(
                "PeriodicTorsionForce",
                " ordering=\"charmm\"",
                &bound.charmm,
            );
            if let Some(script) = &bound.script {
                sections.scripts.push(script.clone());
            }
        }
        section("RBTorsionForce", "", &sections.rb);
        if !sections.custom.is_empty() {
            let energy = if sections.custom.iter().all(|(chi0, _)| *chi0 == 0.0) {
                HARMONIC_IMPROPER_SIGNED
            } else {
                HARMONIC_IMPROPER_ABS
            };
            let mut body = String::from(
                "    <PerTorsionParameter name=\"k\"/>\n    <PerTorsionParameter name=\"theta0\"/>\n",
            );
            for (_, row) in &sections.custom {
                body.push_str(row);
            }
            section(
                "CustomTorsionForce",
                &format!(" energy=\"{energy}\""),
                &body,
            );
        }
        if !sections.cmap_rows.is_empty() {
            let mut body = String::new();
            for map in &sections.cmap_maps {
                let values: Vec<String> = map.iter().map(|v| self.fmt_f(*v)).collect();
                body.push_str(&format!("    <Map>{}</Map>\n", values.join(" ")));
            }
            body.push_str(&sections.cmap_rows);
            section("CMAPTorsionForce", "", &body);
        }
        for force in &sections.custom_forces {
            out.push_str(force);
        }
        out.push_str(&nonbonded);
        for script in &sections.scripts {
            out.push_str(&format!("  <Script>\n{}  </Script>\n", esc(script)));
        }
        out.push_str("</ForceField>\n");
        Ok(out)
    }
}

impl ForceFieldWriter for OpenmmXmlWriter {
    fn write<'a>(
        &self,
        sink: impl Into<Sink<'a>>,
        ff: &ForceField,
    ) -> Result<(), ForceFieldWriteError> {
        put_text(sink.into(), &self.render(ff, None)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::forcefield::{ForceField, Style};
    use crate::ff::ir::Params;
    use crate::io::openmm_xml::reader::OpenmmXmlReader;
    use crate::io::reader::ForceFieldReader;
    use crate::io::writer::WrittenText;

    fn style<'a>(ff: &'a ForceField, category: &str) -> &'a Style {
        ff.styles()
            .iter()
            .find(|s| s.category() == category)
            .expect(category)
    }

    fn type_params(style: &Style, name: &str) -> Params {
        style
            .defs()
            .collect_type_params()
            .into_iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p)
            .expect(name)
    }

    fn write(ff: &ForceField) -> String {
        OpenmmXmlWriter::new().written(ff).unwrap()
    }

    fn small_ff() -> ForceField {
        let mut ff = ForceField::new("tiny");
        ff.def_style("atom", "full", Params::new())
            .unwrap()
            .def_type("CT", &[], Params::from_iter([("mass", 12.011)]))
            .unwrap();
        ff.def_style("bond", "harmonic", Params::new())
            .unwrap()
            .def_type(
                "CT-CT",
                &["CT", "CT"],
                Params::from_iter([("k", 268.0), ("r0", 1.529)]),
            )
            .unwrap();
        ff.def_style("angle", "harmonic", Params::new())
            .unwrap()
            .def_type(
                "CT-CT-CT",
                &["CT", "CT", "CT"],
                Params::from_iter([("k", 58.35), ("theta0", 112.7)]),
            )
            .unwrap();
        ff
    }

    fn close(got: f64, want: f64, what: &str) {
        assert!(
            (got - want).abs() <= 1e-13 * want.abs().max(1.0),
            "{what}: {got} vs {want}"
        );
    }

    #[test]
    fn what_is_written_reads_back_with_the_same_styles_and_parameters() {
        let ff = small_ff();
        let back = OpenmmXmlReader::new().read(write(&ff).as_bytes()).unwrap();
        assert_eq!(back.name, "tiny");
        let bond = style(&back, "bond");
        assert_eq!(bond.name(), "harmonic");
        let bt = type_params(bond, "CT-CT");
        close(bt.get("k").and_then(|v| v.as_num()).unwrap(), 268.0, "k");
        close(bt.get("r0").and_then(|v| v.as_num()).unwrap(), 1.529, "r0");
        let at = type_params(style(&back, "angle"), "CT-CT-CT");
        close(
            at.get("theta0").and_then(|v| v.as_num()).unwrap(),
            112.7,
            "theta0",
        );
        close(at.get("k").and_then(|v| v.as_num()).unwrap(), 58.35, "k");
    }

    /// The torsion series of the only dihedral type of `ff`.
    fn series(ff: &ForceField) -> crate::ff::ir::torsion::FourierSeries {
        let s = style(ff, "dihedral");
        let p = &s.defs().collect_type_params()[0].1;
        ff.registry()
            .with(|r| torsion_series(r, "dihedral", s.name(), s.params(), p))
            .unwrap()
    }

    /// OPLS goes out as RB and reads back as `multi/harmonic`: the same
    /// function of φ, constant included.
    #[test]
    fn opls_torsions_and_pairs_round_trip_through_the_openmm_units() {
        let mut ff = ForceField::new("opls");
        ff.set_special_bonds(crate::ff::ir::SpecialBonds::EXCLUDE_12_13);
        ff.def_style("dihedral", "opls", Params::new())
            .unwrap()
            .def_type(
                "CT-CT-CT-CT",
                &["CT", "CT", "CT", "CT"],
                Params::from_iter([("k1", 1.3), ("k2", -0.05), ("k3", 0.2), ("k4", 0.0)]),
            )
            .unwrap();
        let mut lj = Params::new();
        lj.set("mixing", "geometric");
        ff.def_style("pair", "lj/cut", lj)
            .unwrap()
            .def_type(
                "opls_135",
                &["opls_135"],
                Params::from_iter([("sigma", 3.5), ("epsilon", 0.066)]),
            )
            .unwrap();
        let xml = write(&ff);
        assert!(xml.contains(r#"combining_rule="geometric""#), "{xml}");
        let back = OpenmmXmlReader::new().read(xml.as_bytes()).unwrap();
        assert_eq!(style(&back, "dihedral").name(), "multi/harmonic");
        for phi in [-2.0, 0.3, 1.9] {
            close(series(&back).energy(phi), series(&ff).energy(phi), "E(φ)");
        }
        let pt = type_params(back.get_style("pair", "lj/cut").unwrap(), "opls_135");
        close(
            pt.get("sigma").and_then(|v| v.as_num()).unwrap(),
            3.5,
            "sigma",
        );
        close(
            pt.get("epsilon").and_then(|v| v.as_num()).unwrap(),
            0.066,
            "epsilon",
        );
        assert_eq!(
            back.get_style("pair", "lj/cut")
                .unwrap()
                .params()
                .get("mixing")
                .and_then(|v| v.as_text()),
            Some("geometric")
        );
    }

    /// OpenMM's `createSystem` ignores the root's `combining_rule`: geometric
    /// mixing is also the `<Script>` it runs, once, after the
    /// `<NonbondedForce>` holding σ, ε and the charges. Arithmetic mixing
    /// writes neither.
    #[test]
    fn geometric_mixing_is_written_as_the_script_openmm_runs() {
        let field = |mixing: &str| {
            let mut ff = ForceField::new("opls");
            let mut lj = Params::new();
            lj.set("mixing", mixing);
            ff.def_style("pair", "lj/cut", lj)
                .unwrap()
                .def_type(
                    "opls_135",
                    &["opls_135"],
                    Params::from_iter([("sigma", 3.5), ("epsilon", 0.066)].iter().copied()),
                )
                .unwrap();
            ff.def_style("pair", "coul/cut", Params::new()).unwrap();
            ff.set_special_bonds(crate::ff::ir::SpecialBonds {
                lj: [0.0, 0.0, 0.5],
                coul: [0.0, 0.0, 0.5],
            });
            ff
        };
        let xml = write(&field("geometric"));
        let doc = roxmltree::Document::parse(&xml).unwrap();
        let scripts: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("Script"))
            .collect();
        assert_eq!(scripts.len(), 1, "{xml}");
        assert_eq!(
            scripts[0].text().unwrap().trim(),
            super::super::geometric_mixing::SCRIPT.trim()
        );
        let nonbonded = doc
            .descendants()
            .position(|n| n.has_tag_name("NonbondedForce"))
            .unwrap();
        let script = doc
            .descendants()
            .position(|n| n.has_tag_name("Script"))
            .unwrap();
        assert!(nonbonded < script, "{xml}");
        assert!(xml.contains(r#"sigma="0.35" epsilon="0.276144""#), "{xml}");

        let xml = write(&field("arithmetic"));
        assert!(!xml.contains("<Script>"), "{xml}");
        assert!(!xml.contains("combining_rule"), "{xml}");
    }

    /// A long-range Coulomb is the charges, as a cut one is: `PME` / `Ewald`
    /// is `createSystem`'s `nonbondedMethod`, so the XML is the `coul/cut`
    /// one. Stated Ewald parameters have no place in it and are refused.
    #[test]
    fn a_long_range_coulomb_is_written_as_the_charges() {
        let field = |coul: &str, params: Params| {
            let mut ff = ForceField::new("tiny");
            ff.set_special_bonds(crate::ff::ir::SpecialBonds::EXCLUDE_12_13);
            ff.def_style("atom", "full", Params::new())
                .unwrap()
                .def_type(
                    "CT",
                    &[],
                    Params::from_iter([("mass", 12.011), ("charge", -0.1)].iter().copied()),
                )
                .unwrap();
            ff.def_style("pair", "lj/cut", {
                let mut p = Params::from_iter([("cutoff", 10.0)].iter().copied());
                p.set("mixing", "arithmetic");
                p
            })
            .unwrap()
            .def_type(
                "CT",
                &["CT"],
                Params::from_iter([("epsilon", 0.066), ("sigma", 3.5)].iter().copied()),
            )
            .unwrap();
            ff.def_style("pair", coul, params).unwrap();
            ff
        };
        let cut = write(&field(
            "coul/cut",
            Params::from_iter([("cutoff", 10.0)].iter().copied()),
        ));
        let long = write(&field(
            "coul/long/pme",
            Params::from_iter([("cutoff", 10.0)].iter().copied()),
        ));
        assert_eq!(long, cut);
        assert!(long.contains(r#"charge="-0.1""#), "{long}");
        for key in ["alpha", "grid_x", "order"] {
            let ff = field(
                "coul/long/pme",
                Params::from_iter([("cutoff", 10.0), (key, 0.3)].iter().copied()),
            );
            let err = crate::io::writer::capture(|sink| {
                use crate::io::writer::ForceFieldWriter;
                crate::io::openmm_xml::OpenmmXmlWriter::new()
                    .with_precision(None)
                    .write(sink, &ff)
            })
            .unwrap_err();
            assert!(
                err.contains("coul/long/pme") && err.contains(key) && err.contains("createSystem"),
                "{err}"
            );
        }
    }

    #[test]
    fn stated_coulomb_prefactor_survives_xml_with_the_physical_charges() {
        let fixture = r#"<ForceField><AtomTypes>
            <Type name="N" class="N" element="N" mass="14.01"/>
            </AtomTypes><NonbondedForce coulomb14scale="0.8333333333333334" lj14scale="0.5">
            <Atom type="N" charge="-0.43" sigma="0.32" epsilon="0.70"/>
            </NonbondedForce></ForceField>"#;
        let mut ff = OpenmmXmlReader::new().read(fixture.as_bytes()).unwrap();
        let original = write(&ff);
        assert!(!original.contains("_molpy_coulomb_real"));
        let amber = 18.2223_f64.powi(2);
        ff.get_style_mut("pair", "coul/cut")
            .unwrap()
            .set_param("coulomb", amber);
        let xml = write(&ff);
        let read = OpenmmXmlReader::new().read(xml.as_bytes()).unwrap();
        let coul = read.get_style("pair", "coul/cut").unwrap();
        assert_eq!(coul.params().get("coulomb").unwrap().as_num(), Some(amber));
        let charges = |text: &str| {
            roxmltree::Document::parse(text)
                .unwrap()
                .descendants()
                .filter_map(|n| n.attribute("charge").map(str::to_owned))
                .collect::<Vec<_>>()
        };
        assert!(!charges(&original).is_empty());
        assert_eq!(charges(&xml), charges(&original));
        let changed = xml.replace("import openmm\n", "import sys\n");
        assert_ne!(changed, xml);
        assert!(OpenmmXmlReader::new().read(changed.as_bytes()).is_err());
    }

    /// The `c0..c5` attributes of the only `<Proper>` under `<RBTorsionForce>`.
    fn rb_coefficients(xml: &str) -> [f64; 6] {
        let doc = roxmltree::Document::parse(xml).expect("well-formed XML");
        let propers: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("Proper"))
            .filter(|n| n.parent().is_some_and(|p| p.has_tag_name("RBTorsionForce")))
            .collect();
        assert_eq!(propers.len(), 1, "{xml}");
        let mut c = [0.0; 6];
        for (i, ci) in c.iter_mut().enumerate() {
            let raw = propers[0]
                .attribute(format!("c{i}").as_str())
                .unwrap_or_else(|| panic!("missing c{i}: {xml}"));
            *ci = raw.parse().expect("numeric coefficient");
        }
        c
    }

    fn one_torsion(style_name: &str, params: Params) -> ForceField {
        let mut ff = ForceField::new("t");
        ff.def_style("dihedral", style_name, Params::new())
            .unwrap()
            .def_type("HC-CT-CT-HC", &["HC", "CT", "CT", "HC"], params)
            .unwrap();
        ff
    }

    /// k3 = 0.3 kcal/mol → F3 = 1.2552 kJ/mol: C0 = ½F3 = 0.6276,
    /// C1 = 1.5·F3 = 1.8828, C3 = −2·F3 = −2.5104, C2 = C4 = C5 = 0 (kJ/mol).
    #[test]
    fn opls_fourier_torsion_is_written_as_rb_in_kj() {
        let ff = one_torsion(
            "opls",
            Params::from_iter([("k1", 0.0), ("k2", 0.0), ("k3", 0.3), ("k4", 0.0)]),
        );
        let c = rb_coefficients(&write(&ff));
        let want = [0.6276, 1.8828, 0.0, -2.5104, 0.0, 0.0];
        for (i, (got, want)) in c.iter().zip(want).enumerate() {
            assert!((got - want).abs() < 1e-12, "c{i}: got {got}, want {want}");
        }
    }

    /// `multi/harmonic` and `nharmonic` (N = 6) are RB with `Cₙ = (−1)ⁿ Aₙ₊₁`,
    /// and read back as the same style, parameter for parameter.
    #[test]
    fn polynomial_torsions_round_trip_through_rb() {
        for (name, a) in [
            ("multi/harmonic", vec![0.18, -0.54, 0.1, 0.72, -0.3]),
            ("nharmonic", vec![0.18, -0.54, 0.1, 0.72, -0.3, 0.25]),
        ] {
            let mut p = Params::new();
            for (i, v) in a.iter().enumerate() {
                p.set(&format!("a{}", i + 1), *v);
            }
            let ff = one_torsion(name, p);
            let xml = write(&ff);
            let c = rb_coefficients(&xml);
            close(c[1], 0.54 * 4.184, "C1 = −A2");
            let back = OpenmmXmlReader::new().read(xml.as_bytes()).unwrap();
            let bp = type_params(back.get_style("dihedral", name).unwrap(), "HC-CT-CT-HC");
            for (i, v) in a.iter().enumerate() {
                close(
                    bp.get(&format!("a{}", i + 1))
                        .and_then(|v| v.as_num())
                        .unwrap(),
                    *v,
                    name,
                );
            }
        }
    }

    /// `harmonic` (`k[1 + d cos nφ]`), `class2` and `charmm` (w = 0) are
    /// periodic terms, constant included, so the energy at every φ is kept.
    #[test]
    fn cosine_torsions_are_written_as_periodic_terms() {
        for (name, p) in [
            (
                "harmonic",
                Params::from_iter([("k", 0.7), ("sign", -1.0), ("periodicity", 2.0)]),
            ),
            (
                "class2",
                Params::from_iter([("k1", 0.4), ("phi1", 30.0), ("k3", -0.2), ("phi3", 0.0)]),
            ),
            (
                "charmm",
                Params::from_iter([
                    ("k", 0.2),
                    ("periodicity", 3.0),
                    ("phase", 180.0),
                    ("w", 0.0),
                ]),
            ),
        ] {
            let ff = one_torsion(name, p);
            let back = OpenmmXmlReader::new().read(write(&ff).as_bytes()).unwrap();
            assert_eq!(style(&back, "dihedral").name(), "periodic");
            for phi in [-2.5, -0.4, 0.0, 1.1, 3.0] {
                close(series(&back).energy(phi), series(&ff).energy(phi), name);
            }
        }
    }

    fn improper_params(ff: &ForceField) -> Vec<(String, Params)> {
        ff.styles()
            .iter()
            .filter(|s| s.category() == "improper")
            .flat_map(|s| {
                s.defs()
                    .types()
                    .iter()
                    .map(|t| (format!("{}:{}", s.name(), t.name), t.params.clone()))
            })
            .collect()
    }

    /// A multi-term periodic proper is written in OpenMM's spelling and reads
    /// back term for term.
    #[test]
    fn periodic_propers_round_trip_term_for_term() {
        let terms = [
            ("k1", 0.15),
            ("periodicity1", 3.0),
            ("phase1", 0.0),
            ("k2", 0.25),
            ("periodicity2", 1.0),
            ("phase2", 180.0),
        ];
        let ff = one_torsion("periodic", Params::from_iter(terms.iter().copied()));
        let back = OpenmmXmlReader::new().read(write(&ff).as_bytes()).unwrap();
        let p = type_params(style(&back, "dihedral"), "HC-CT-CT-HC");
        for (key, want) in terms {
            close(p.get(key).and_then(|v| v.as_num()).unwrap(), want, key);
        }
    }

    /// Impropers go out as OpenMM `<Improper>` rows under
    /// `<PeriodicTorsionForce>`: the stored AMBER order `C-O-N-CT` (centre `N`
    /// third) is written centre first, `class1="N" class2="C" class3="O"
    /// class4="CT"`, whose dihedral OpenMM prices as `(c2, c3, c1, c4)` =
    /// `C-O-N-CT`, and reads back as stored.
    #[test]
    fn a_periodic_improper_round_trips_through_openmm_order() {
        let mut ff = ForceField::new("amber");
        ff.def_style("improper", "periodic", Params::new())
            .unwrap()
            .def_type(
                "C-O-N-CT",
                &["C", "O", "N", "CT"],
                Params::from_iter([("k", 10.5), ("periodicity", 2.0), ("phase", 180.0)]),
            )
            .unwrap();
        let xml = write(&ff);
        assert!(!xml.contains("PeriodicImproperForce"), "{xml}");
        assert!(
            xml.contains(r#"<Improper class1="N" class2="C" class3="O" class4="CT""#),
            "{xml}"
        );
        let back = OpenmmXmlReader::new().read(xml.as_bytes()).unwrap();
        let got = improper_params(&back);
        assert_eq!(got.len(), 1, "{got:?}");
        let (name, p) = &got[0];
        assert_eq!(name, "periodic:C-O-N-CT");
        close(p.get("k").and_then(|v| v.as_num()).unwrap(), 10.5, "k");
        assert_eq!(p.get("periodicity").and_then(|v| v.as_num()), Some(2.0));
        close(
            p.get("phase").and_then(|v| v.as_num()).unwrap(),
            180.0,
            "phase",
        );
    }

    /// LAMMPS's `cvff` prices the dihedral I-J-K-L with I the centre: the
    /// `CustomTorsionForce` of its expression with `ordering="charmm"`, which
    /// prices an improper's atoms in the row's order, the centre first; a
    /// wildcard endpoint (OpenMM would re-order the atoms) is refused.
    #[test]
    fn a_cvff_improper_is_a_charmm_ordered_custom_torsion() {
        let cvff = |ends: [&str; 4]| {
            let mut ff = ForceField::new("cvff");
            ff.def_style("improper", "cvff", Params::new())
                .unwrap()
                .def_type(
                    "CA-CA-CA-HA",
                    &ends,
                    Params::from_iter([("k", 1.1), ("sign", -1.0), ("periodicity", 2.0)]),
                )
                .unwrap();
            OpenmmXmlWriter::new().written(&ff)
        };
        let xml = cvff(["CA", "CA", "CA", "HA"]).unwrap();
        assert!(
            xml.contains(
                "<CustomTorsionForce energy=\"4.184*(k*(1+sign*cos(periodicity*theta)))\" \
                 ordering=\"charmm\">"
            ),
            "{xml}"
        );
        assert!(
            xml.contains(
                "<Improper class1=\"CA\" class2=\"CA\" class3=\"CA\" class4=\"HA\" k=\"1.1\" \
                 sign=\"-1.0\" periodicity=\"2.0\"/>"
            ),
            "{xml}"
        );
        let err = cvff(["CA", "", "CA", "HA"]).unwrap_err();
        assert!(
            err.contains("OpenMM XML has no form for improper `cvff`") && err.contains("wildcard"),
            "{err}"
        );
    }

    /// A `dihedral charmm` term with a 1-4 weight has no OpenMM form.
    #[test]
    fn a_charmm_dihedral_with_a_weight_is_refused() {
        let ff = one_torsion(
            "charmm",
            Params::from_iter([("k", 0.2), ("periodicity", 3.0), ("phase", 0.0), ("w", 1.0)]),
        );
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(err.contains("w = 1"), "{err}");
    }

    /// Styles with no OpenMM form are refused by name, never skipped: no
    /// native tag and no expression (`dihedral mmff_torsion`), or an
    /// expression with no exact `Custom*Force` (`pair buck`: its parameters
    /// do not mix, so a pair's are a cross row's). A style with an expression
    /// is its `Custom*Force` (`bond morse`).
    #[test]
    fn styles_without_an_openmm_form_are_refused_by_name() {
        let ff = one_torsion("mmff_torsion", Params::from_iter([("v1", 1.0)]));
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(
            err.contains("OpenMM XML has no form for dihedral `mmff_torsion`"),
            "{err}"
        );
        let mut ff = ForceField::new("x");
        ff.def_style("bond", "morse", Params::new())
            .unwrap()
            .def_type(
                "A-B",
                &["A", "B"],
                Params::from_iter([("d0", 1.0), ("alpha", 1.0), ("r0", 1.0)]),
            )
            .unwrap();
        let xml = OpenmmXmlWriter::new().written(&ff).unwrap();
        assert!(
            xml.contains("<CustomBondForce energy=\"4.184*(d0*(1-exp(-alpha*(10*r-r0)))^2)\">"),
            "{xml}"
        );
        let mut ff = ForceField::new("x");
        ff.def_style("pair", "buck", Params::new())
            .unwrap()
            .def_type(
                "A",
                &["A"],
                Params::from_iter([("a", 1.0), ("rho", 1.0), ("c", 1.0)]),
            )
            .unwrap();
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(
            err.contains("pair `buck`") && err.contains("does not mix"),
            "{err}"
        );
    }

    /// A harmonic improper is OpenMM's CHARMM `<CustomTorsionForce>`, in the
    /// stored order; `chi0 ≠ 0` takes the `abs(theta)` form, which LAMMPS's
    /// χ = |φ| is.
    #[test]
    fn harmonic_improper_round_trips_through_custom_torsion() {
        for (chi0, energy) in [
            (0.0, HARMONIC_IMPROPER_SIGNED),
            (12.0, HARMONIC_IMPROPER_ABS),
        ] {
            let mut ff = ForceField::new("charmm");
            ff.def_style("improper", "harmonic", Params::new())
                .unwrap()
                .def_type(
                    "C-O-N-CT",
                    &["C", "O", "N", "CT"],
                    Params::from_iter([("k", 120.0), ("chi0", chi0)]),
                )
                .unwrap();
            let xml = write(&ff);
            assert!(xml.contains(&format!("energy=\"{energy}\"")), "{xml}");
            let got = improper_params(&OpenmmXmlReader::new().read(xml.as_bytes()).unwrap());
            assert_eq!(got[0].0, "harmonic:C-O-N-CT");
            close(
                got[0].1.get("k").and_then(|v| v.as_num()).unwrap(),
                120.0,
                "k",
            );
            close(
                got[0].1.get("chi0").and_then(|v| v.as_num()).unwrap(),
                chi0,
                "chi0",
            );
        }
    }

    /// An explicit LJ cross row is an `<NBFixPair>` of a `<LennardJonesForce>`
    /// (`arithmetic` mixing), beside a `<NonbondedForce>` at ε = 0; geometric
    /// mixing with a cross row has no OpenMM form.
    #[test]
    fn an_lj_cross_row_is_an_nbfix_pair() {
        let mut ff = ForceField::new("charmm");
        ff.set_special_bonds(crate::ff::ir::SpecialBonds::EXCLUDE_12_13);
        let mut arithmetic = Params::new();
        arithmetic.set("mixing", "arithmetic");
        ff.def_style("pair", "lj/cut", arithmetic)
            .unwrap()
            .def_type(
                "A",
                &["A"],
                Params::from_iter([("sigma", 3.0), ("epsilon", 0.1)]),
            )
            .unwrap()
            .def_type(
                "B",
                &["B"],
                Params::from_iter([("sigma", 2.0), ("epsilon", 0.3)]),
            )
            .unwrap()
            .def_type(
                "A-B",
                &["A", "B"],
                Params::from_iter([("sigma", 2.0), ("epsilon", 0.9)]),
            )
            .unwrap();
        let xml = write(&ff);
        assert!(xml.contains("<NBFixPair type1=\"A\" type2=\"B\""), "{xml}");
        let back = OpenmmXmlReader::new().read(xml.as_bytes()).unwrap();
        let lj = back.get_style("pair", "lj/charmm").expect("lj/charmm");
        let fix = type_params(lj, "A-B");
        close(
            fix.get("epsilon").and_then(|v| v.as_num()).unwrap(),
            0.9,
            "epsilon",
        );

        let mut geo = ff.clone();
        geo.get_style_mut("pair", "lj/cut")
            .unwrap()
            .set_param("mixing", "geometric");
        let err = OpenmmXmlWriter::new().written(&geo).unwrap_err();
        assert!(
            err.contains("Geometric") && err.contains("cross rows"),
            "{err}"
        );
    }

    /// An expression pair style with a cross row: each pair value is a table
    /// over the two atoms' types, a stated cross row's value where there is
    /// one and the mixed value elsewhere; one that does not mix and has no
    /// cross row is refused.
    #[test]
    fn an_expression_pair_cross_row_is_a_table_over_the_types() {
        let mut ff = ForceField::new("cross");
        ff.set_special_bonds(crate::ff::ir::SpecialBonds::EXCLUDE_12_13);
        let atoms = ff.def_style("atom", "full", Params::new()).unwrap();
        for name in ["A", "B", "C"] {
            atoms
                .def_type(name, &[], Params::from_iter([("mass", 1.0)]))
                .unwrap();
        }
        let mut style = Params::from_iter([("cutoff", 9.0)]);
        style.set("mixing", "arithmetic");
        let row = |s: f64, e: f64| Params::from_iter([("sigma", s), ("epsilon", e)]);
        ff.def_style("pair", "lj/class2", style)
            .unwrap()
            .def_type("A", &["A"], row(3.0, 1.0))
            .unwrap()
            .def_type("B", &["B"], row(2.0, 4.0))
            .unwrap()
            .def_type("C", &["C"], row(4.0, 9.0))
            .unwrap()
            .def_type("A-B", &["A", "B"], row(5.0, 0.5))
            .unwrap();
        let xml = write(&ff);
        let doc = roxmltree::Document::parse(&xml).unwrap();
        let tables: Vec<Vec<f64>> = doc
            .descendants()
            .filter(|n| n.has_tag_name("Function"))
            .map(|n| {
                assert_eq!(n.attribute("type"), Some("Discrete2D"));
                assert_eq!(
                    (n.attribute("xsize"), n.attribute("ysize")),
                    (Some("3"), Some("3"))
                );
                let values = n.text().unwrap().split_whitespace();
                values.map(|v| v.parse().unwrap()).collect()
            })
            .collect();
        let sigma = vec![3.0, 5.0, 3.5, 5.0, 2.0, 3.0, 3.5, 3.0, 4.0];
        let epsilon = vec![1.0, 0.5, 3.0, 0.5, 4.0, 6.0, 3.0, 6.0, 9.0];
        assert_eq!(tables.len(), 2, "{xml}");
        assert!(
            tables.contains(&sigma) && tables.contains(&epsilon),
            "{xml}"
        );
        let indices: Vec<_> = doc
            .descendants()
            .filter(|n| n.has_tag_name("Atom"))
            .map(|n| {
                (
                    n.attribute("type").unwrap(),
                    n.attribute("mpPair0Type").unwrap(),
                )
            })
            .collect();
        assert_eq!(indices, [("A", "0"), ("B", "1"), ("C", "2")]);

        // `buck` does not mix: the pair A-C has no row.
        let row = Params::from_iter([("a", 1.0), ("rho", 1.0), ("c", 1.0)]);
        let mut buck = ForceField::new("buck");
        buck.set_special_bonds(crate::ff::ir::SpecialBonds::EXCLUDE_12_13);
        let atoms = buck.def_style("atom", "full", Params::new()).unwrap();
        for name in ["A", "B", "C"] {
            atoms
                .def_type(name, &[], Params::from_iter([("mass", 1.0)]))
                .unwrap();
        }
        let style = buck.def_style("pair", "buck", Params::new()).unwrap();
        for (name, ends) in [
            ("A", ["A", "A"]),
            ("B", ["B", "B"]),
            ("C", ["C", "C"]),
            ("A-B", ["A", "B"]),
            ("B-C", ["B", "C"]),
        ] {
            style.def_type(name, &ends, row.clone()).unwrap();
        }
        let err = OpenmmXmlWriter::new().written(&buck).unwrap_err();
        assert!(err.contains("{C, A}") || err.contains("{A, C}"), "{err}");
        buck.get_style_mut("pair", "buck")
            .unwrap()
            .def_type("A-C", &["A", "C"], row)
            .unwrap();
        assert_eq!(write(&buck).matches("type=\"Discrete2D\"").count(), 3);
    }

    /// `lj/charmm` under LAMMPS's semantics (`one_four` regular) with its own
    /// 1-4 parameters at a non-zero 1-4 weight: OpenMM would price the 1-4
    /// pairs with them, so it is refused.
    #[test]
    fn regular_one_four_with_own_14_parameters_is_refused() {
        let mut ff = ForceField::new("x");
        let mut sp = Params::new();
        sp.set("mixing", "arithmetic");
        ff.def_style("pair", "lj/charmm", sp)
            .unwrap()
            .def_type(
                "A",
                &["A"],
                Params::from_iter([
                    ("sigma", 3.0),
                    ("epsilon", 0.1),
                    ("sigma14", 2.5),
                    ("epsilon14", 0.05),
                ]),
            )
            .unwrap();
        ff.set_special_bonds(crate::ff::ir::SpecialBonds {
            lj: [0.0, 0.0, 0.5],
            coul: [0.0, 0.0, 0.5],
        });
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(err.contains("one_four"), "{err}");
        ff.get_style_mut("pair", "lj/charmm")
            .unwrap()
            .set_param("one_four", "epsilon14");
        let xml = write(&ff);
        assert!(xml.contains("sigma14=\"0.25\""), "{xml}");
    }

    #[test]
    fn the_precision_bounds_the_written_decimals() {
        let ff = small_ff();
        // r0 = 1.529 Å is written as 0.1529 nm.
        let coarse = OpenmmXmlWriter::new()
            .with_precision(Some(2))
            .written(&ff)
            .unwrap();
        assert!(coarse.contains("length=\"0.15\""), "{coarse}");
        let fine = OpenmmXmlWriter::new()
            .with_precision(Some(4))
            .written(&ff)
            .unwrap();
        assert!(fine.contains("length=\"0.1529\""), "{fine}");
    }

    /// OpenMM requires a class on every `<Type>`: a type without one is
    /// written as its own class, and its rows still name it.
    #[test]
    fn a_classless_type_is_its_own_class() {
        let xml = write(&small_ff());
        assert!(
            xml.contains(r#"<Type name="CT" class="CT" mass="12.011"/>"#),
            "{xml}"
        );
        assert!(xml.contains(r#"<Bond class1="CT" class2="CT""#), "{xml}");
    }

    /// Two types OpenMM would match on the same labels: the same row twice is
    /// written once; other parameters are refused, naming both types.
    #[test]
    fn two_types_on_the_same_labels_are_one_row_or_refused() {
        let mut ff = small_ff();
        let bond = ff.get_style_mut("bond", "harmonic").unwrap();
        bond.def_type(
            "CT-CT@again",
            &["CT", "CT"],
            Params::from_iter([("k", 268.0), ("r0", 1.529)]),
        )
        .unwrap();
        let xml = write(&ff);
        assert_eq!(xml.matches("<Bond ").count(), 1, "{xml}");
        ff.get_style_mut("bond", "harmonic")
            .unwrap()
            .def_type(
                "CT-CT@other",
                &["CT", "CT"],
                Params::from_iter([("k", 300.0), ("r0", 1.529)]),
            )
            .unwrap();
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(
            err.contains("CT-CT@other") && err.contains("same labels"),
            "{err}"
        );
        // A proper's periodic and RB rows on one quartet: OpenMM adds both.
        let mut ff = small_ff();
        for (style, params) in [
            (
                "periodic",
                Params::from_iter([("k", 1.0), ("periodicity", 3.0), ("phase", 0.0)]),
            ),
            (
                "opls",
                Params::from_iter([("k1", 1.0), ("k2", 0.0), ("k3", 0.5), ("k4", 0.0)]),
            ),
        ] {
            ff.def_style("dihedral", style, Params::new())
                .unwrap()
                .def_type(&format!("t-{style}"), &["CT", "CT", "CT", "CT"], params)
                .unwrap();
        }
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(err.contains("Proper"), "{err}");
    }

    /// The writer converts from real units, and OpenMM's Lennard-Jones is the
    /// unshifted 12-6: another preset or a shifted / Mie `lj/cut` is refused.
    #[test]
    fn other_units_and_a_shifted_lj_are_refused() {
        let mut ff = small_ff();
        ff.set_units("metal");
        assert!(
            OpenmmXmlWriter::new()
                .written(&ff)
                .unwrap_err()
                .contains("metal")
        );
        let mut ff = small_ff();
        ff.def_style(
            "pair",
            "lj/cut",
            Params::from_iter([("cutoff", 10.0), ("shift", 1.0)]),
        )
        .unwrap()
        .def_type(
            "CT",
            &["CT"],
            Params::from_iter([("epsilon", 0.1), ("sigma", 3.4)]),
        )
        .unwrap();
        assert!(
            OpenmmXmlWriter::new()
                .written(&ff)
                .unwrap_err()
                .contains("shift")
        );
    }

    #[test]
    fn a_polarization_style_is_refused_by_name() {
        let mut ff = small_ff();
        ff.def_style("polarization", "thole", Params::new())
            .unwrap();
        let err = OpenmmXmlWriter::new().written(&ff).unwrap_err();
        assert!(
            err.contains("polarization") && err.contains("thole"),
            "{err}"
        );
    }
}
