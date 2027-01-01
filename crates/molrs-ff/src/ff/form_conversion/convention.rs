//! A force field moved between non-bonded **conventions** — the combining
//! rule of its Lennard-Jones self rows and its 1-4 weights — with what the
//! move loses.
//!
//! Two force fields of one functional form still disagree when they are read
//! under different conventions: AMBER / GAFF mix σ arithmetically and weight
//! 1-4 Coulomb by 1/1.2, OPLS-AA mixes geometrically and weights it by ½.
//! Neither difference is a change of basis, so neither is exact:
//!
//! * [`ForceField::fit_mixing`] refits the self rows' σ so that the target
//!   rule gives, over every pair of them, the pair σ the source rule gave;
//! * [`ForceField::absorb_one_four`] moves the 1-4 pair energy by which a
//!   reference field differs from this one into this field's bonded rows, to
//!   first order: the Fourier coefficients of the difference along each
//!   dihedral into its series, the dihedral-averaged gradient into the
//!   equilibrium values of the bonds and angles on the path.
//!
//! Both return the residual beside the field. Neither decides what residual
//! is acceptable.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use molrs::core::keys::{ATOMI, ATOMJ};
use molrs::core::schema::block_names::{ANGLES, ATOMS, BONDS, DIHEDRALS, PAIRS};
use molrs::core::{Block, Frame};
use molrs::op::{F, Idx};
use ndarray::Array1;

use crate::ff::compile::PotentialCompiler;
use crate::ff::forcefield::ForceField;
use crate::ff::ir::torsion::{FourierSeries, PeriodicForm};
use crate::ff::ir::{CombiningRule, IrError};
use crate::ff::potential::{Accumulator, Potential};
use crate::ff::special_pairs::SpecialPairs;

/// The points of the dihedral over which a 1-4 difference is read.
const PHI_POINTS: usize = 72;
/// The highest order of the difference a dihedral series takes.
const ORDERS: usize = 4;

/// One self row [`ForceField::fit_mixing`] refitted.
#[derive(Clone, Debug, PartialEq)]
pub struct MixedType {
    /// The pair style.
    pub style: String,
    /// The row.
    pub type_: String,
    /// σ before.
    pub from: F,
    /// σ after.
    pub to: F,
}

/// What [`ForceField::fit_mixing`] loses: the relative error of the pair σ
/// over every unlike pair of self rows with no cross row of its own, each
/// pair weighted by its well depth squared (`εᵢεⱼ`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct MixResidual {
    /// Weighted RMS relative error with σ left as it was.
    pub rms_before: F,
    /// Weighted RMS relative error after the fit.
    pub rms_after: F,
    /// Largest relative error over pairs of non-zero weight, before.
    pub max_before: F,
    /// Largest relative error over pairs of non-zero weight, after.
    pub max_after: F,
    /// Every row whose σ moved.
    pub types: Vec<MixedType>,
}

/// One parameter [`ForceField::absorb_one_four`] moved.
#[derive(Clone, Debug, PartialEq)]
pub struct ShiftedParam {
    /// `bond`, `angle` or `dihedral`.
    pub category: String,
    /// The row.
    pub type_: String,
    /// `r0`, `theta0`, or `series` for a dihedral.
    pub param: String,
    /// The shift: a length, degrees, or the largest change of a cosine
    /// coefficient of the series.
    pub shift: F,
}

/// What [`ForceField::absorb_one_four`] did and left.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct OneFourResidual {
    /// 1-4 pairs whose difference was folded.
    pub folded: usize,
    /// 1-4 pairs no dihedral row of the frame ends on: nothing folded.
    pub unfolded: usize,
    /// RMS over the folded pairs and the dihedral of the part of the
    /// difference outside the series (orders above 4).
    pub unrepresented_rms: F,
    /// RMS over the folded pairs and the dihedral of the gradient along each
    /// bond and angle that its dihedral average does not hold — the strain a
    /// form without bond-torsion and angle-torsion terms cannot take
    /// (energy per length, energy per radian).
    pub bond_strain_rms: F,
    /// As [`bond_strain_rms`](Self::bond_strain_rms), for the angles.
    pub angle_strain_rms: F,
    /// Every row that moved.
    pub shifts: Vec<ShiftedParam>,
}

impl OneFourResidual {
    /// The largest `|shift|` of `param` (`r0`, `theta0`, `series`).
    pub fn max_shift(&self, param: &str) -> F {
        self.shifts
            .iter()
            .filter(|s| s.param == param)
            .map(|s| s.shift.abs())
            .fold(0.0, F::max)
    }
}

fn malformed(style: &str, reason: impl Into<String>) -> IrError {
    IrError::Malformed {
        style: style.to_owned(),
        reason: reason.into(),
    }
}

fn pair_sigma(rule: CombiningRule, a: F, b: F) -> F {
    match rule {
        CombiningRule::Arithmetic => 0.5 * (a + b),
        CombiningRule::Geometric => (a * b).sqrt(),
        CombiningRule::SixthPower => (0.5 * (a.powi(6) + b.powi(6))).powf(1.0 / 6.0),
    }
}

/// `x` with `A x = b`, `A` symmetric positive definite (row-major, `n × n`).
fn solve_spd(mut a: Vec<F>, mut b: Vec<F>, n: usize) -> Option<Vec<F>> {
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        let d = d.sqrt();
        a[j * n + j] = d;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / d;
        }
    }
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= a[i * n + k] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= a[k * n + i] * b[k];
        }
        b[i] = s / a[i * n + i];
    }
    Some(b)
}

impl ForceField {
    /// The force field under the combining rule `rule`: every pair style
    /// that states a `mixing` gets it, and its self rows' σ are refitted by
    /// weighted least squares so that `rule` reproduces, over every pair of
    /// self rows (like pairs included), the pair σ the style's own rule
    /// gives. A pair's weight is `εᵢεⱼ`; a pair with a cross row of its own
    /// follows no rule and is left out; a row with `ε = 0` keeps its σ. ε is
    /// untouched: arithmetic and geometric mix it alike.
    ///
    /// Rows that state the same `(ε, σ)` are one unknown, so a field with one
    /// type per atom of a liquid costs what its distinct rows cost.
    ///
    /// # Errors
    ///
    /// [`IrError::Malformed`] for a `sixthpower` source or target (it mixes
    /// ε with σ, which this fit does not hold), a self row without a
    /// positive σ or a non-negative ε, or a style whose rows admit no fit.
    pub fn fit_mixing(&self, rule: CombiningRule) -> Result<(ForceField, MixResidual), IrError> {
        let mut out = self.clone();
        let mut residual = MixResidual::default();
        let (mut sum_w, mut sq_before, mut sq_after) = (0.0, 0.0, 0.0);
        for style in self.get_styles("pair") {
            let Some(own) = style.params().get("mixing").and_then(|v| v.as_text()) else {
                continue;
            };
            let name = format!("pair {}", style.name());
            let from = CombiningRule::parse(own).map_err(|e| malformed(&name, e))?;
            if from == CombiningRule::SixthPower || rule == CombiningRule::SixthPower {
                return Err(malformed(
                    &name,
                    "fit_mixing: the sixthpower rule mixes ε with σ; only arithmetic and \
                     geometric are fitted",
                ));
            }
            let rows = style.type_rows();
            let mut selves: Vec<(&str, F, F)> = Vec::new();
            let mut crossed: std::collections::HashSet<(&str, &str)> = Default::default();
            for (type_, ends, params) in &rows {
                if ends[0] != ends[1] {
                    crossed.insert((ends[0], ends[1]));
                    crossed.insert((ends[1], ends[0]));
                    continue;
                }
                let read = |key: &str| {
                    params.get(key).and_then(|v| v.as_num()).ok_or_else(|| {
                        malformed(
                            &name,
                            format!("fit_mixing: the row '{type_}' states no {key}"),
                        )
                    })
                };
                let (eps, sigma) = (read("epsilon")?, read("sigma")?);
                if sigma.is_nan() || sigma <= 0.0 || eps.is_nan() || eps < 0.0 {
                    return Err(malformed(
                        &name,
                        format!("fit_mixing: the row '{type_}' has ε = {eps}, σ = {sigma}"),
                    ));
                }
                selves.push((ends[0], eps, sigma));
            }
            if from == rule || selves.is_empty() {
                out.get_style_mut("pair", style.name())
                    .expect("a style of the copy")
                    .set_param("mixing", rule.name());
                continue;
            }
            // Distinct (ε, σ), with how many rows state each. A row with a
            // cross row keeps its own class, so that the pairs left out are
            // left out for it alone.
            let mut classes: Vec<(F, F, F)> = Vec::new(); // ε, σ, multiplicity
            let mut class_of = vec![0usize; selves.len()];
            let mut index: HashMap<(u64, u64), usize> = HashMap::new();
            let mut alone: Vec<Option<&str>> = Vec::new();
            for (r, &(atom, eps, sigma)) in selves.iter().enumerate() {
                let has_cross = crossed.iter().any(|(a, _)| *a == atom);
                let key = (eps.to_bits(), sigma.to_bits());
                class_of[r] = match index.get(&key) {
                    Some(&c) if !has_cross => {
                        classes[c].2 += 1.0;
                        c
                    }
                    _ => {
                        classes.push((eps, sigma, 1.0));
                        alone.push(has_cross.then_some(atom));
                        if !has_cross {
                            index.insert(key, classes.len() - 1);
                        }
                        classes.len() - 1
                    }
                };
            }
            let n = classes.len();
            // Unknown per class with ε > 0: ln σ (geometric target, where
            // ln σᵢ + ln σⱼ = 2 ln s) or σ (arithmetic, σᵢ + σⱼ = 2 s, the
            // equation divided by s so that the residual is relative).
            let free: Vec<usize> = (0..n).filter(|&c| classes[c].0 > 0.0).collect();
            let slot: HashMap<usize, usize> =
                free.iter().enumerate().map(|(s, &c)| (c, s)).collect();
            let m = free.len();
            let (mut a, mut b) = (vec![0.0; m * m], vec![0.0; m]);
            let mut pairs: Vec<(usize, usize, F, F)> = Vec::new(); // i, j, weight, target σ
            for i in 0..n {
                for j in i..n {
                    let (ei, si, mi) = classes[i];
                    let (ej, sj, mj) = classes[j];
                    if let (Some(x), Some(y)) = (alone[i], alone[j])
                        && crossed.contains(&(x, y))
                    {
                        continue;
                    }
                    let count = if i == j {
                        mi * (mi + 1.0) / 2.0
                    } else {
                        mi * mj
                    };
                    let w = count * ei * ej;
                    if w == 0.0 {
                        continue;
                    }
                    pairs.push((i, j, w, pair_sigma(from, si, sj)));
                }
            }
            for &(i, j, w, target) in &pairs {
                let (scale, rhs) = match rule {
                    CombiningRule::Geometric => (1.0, 2.0 * target.ln()),
                    _ => (1.0 / target, 2.0),
                };
                let (si, sj) = (slot[&i], slot[&j]);
                let w = w * scale * scale;
                a[si * m + si] += w;
                a[sj * m + sj] += w;
                a[si * m + sj] += w;
                a[sj * m + si] += w;
                b[si] += w * rhs / scale;
                b[sj] += w * rhs / scale;
            }
            let x = solve_spd(a, b, m)
                .ok_or_else(|| malformed(&name, "fit_mixing: the self rows admit no σ fit"))?;
            let fitted: Vec<F> = (0..n)
                .map(|c| match slot.get(&c) {
                    None => classes[c].1,
                    Some(&s) if rule == CombiningRule::Geometric => x[s].exp(),
                    Some(&s) => x[s],
                })
                .collect();
            if let Some(c) = (0..n).find(|&c| !(fitted[c] > 0.0 && fitted[c].is_finite())) {
                return Err(malformed(
                    &name,
                    format!("fit_mixing: the fit gives σ = {} for a row", fitted[c]),
                ));
            }
            for &(i, j, w, target) in &pairs {
                if i == j {
                    continue;
                }
                let before = pair_sigma(rule, classes[i].1, classes[j].1) / target - 1.0;
                let after = pair_sigma(rule, fitted[i], fitted[j]) / target - 1.0;
                sum_w += w;
                sq_before += w * before * before;
                sq_after += w * after * after;
                residual.max_before = residual.max_before.max(before.abs());
                residual.max_after = residual.max_after.max(after.abs());
            }
            let target = out
                .get_style_mut("pair", style.name())
                .expect("a style of the copy");
            target.set_param("mixing", rule.name());
            for (r, (type_, ends, _)) in rows.iter().filter(|(_, e, _)| e[0] == e[1]).enumerate() {
                let (from_sigma, to_sigma) = (selves[r].2, fitted[class_of[r]]);
                debug_assert_eq!(ends[0], selves[r].0);
                if to_sigma != from_sigma {
                    target.set_type_param(type_, "sigma", to_sigma);
                    residual.types.push(MixedType {
                        style: name.clone(),
                        type_: (*type_).to_owned(),
                        from: from_sigma,
                        to: to_sigma,
                    });
                }
            }
        }
        if sum_w > 0.0 {
            residual.rms_before = (sq_before / sum_w).sqrt();
            residual.rms_after = (sq_after / sum_w).sqrt();
        }
        Ok((out, residual))
    }

    /// This force field with the 1-4 pair energy by which `reference`
    /// differs from it on `frame` moved into its bonded rows, to first order.
    ///
    /// For each dihedral row `i-j-k-l` whose ends are a 1-4 pair, the
    /// difference `D(φ) = E₁₄(reference) − E₁₄(self)` of that pair is read
    /// at 72 dihedral angles on the geometry of this field's own `r0` and
    /// `θ0` along the path. Its cosine coefficients of order 1…4 are added to
    /// the row's series; its dihedral-averaged gradient `g` along each of
    /// the three bonds and two angles shifts their equilibrium value by
    /// `−g / 2K`. A pair several dihedral rows end on is shared equally
    /// among them; a row type several rows of the frame use takes their mean.
    /// The two fields must type the frame alike; they may differ in pair
    /// parameters, mixing and 1-4 weights.
    ///
    /// Pair energies are the fields' own: each is compiled on the two atoms
    /// with their `pairs` row.
    ///
    /// # Errors
    ///
    /// [`IrError::Malformed`] when this field has no `bond harmonic`,
    /// `angle harmonic` and `dihedral periodic` rows for the frame's typed
    /// rows (convert with [`canonical`](Self::canonical) first), when the
    /// frame lacks the typed `bonds` / `angles` / `dihedrals` blocks, an
    /// `atoms` `type` column or its special pairs, or when a pair cannot be
    /// priced.
    pub fn absorb_one_four(
        &self,
        frame: &Frame,
        reference: &ForceField,
    ) -> Result<(ForceField, OneFourResidual), IrError> {
        const WHAT: &str = "absorb_one_four";
        let bad = |reason: String| malformed(WHAT, reason);
        let index = |block: &Block, name: &str, key: &str| -> Result<Vec<usize>, IrError> {
            block
                .get(key)
                .and_then(|c| c.get::<u64>())
                .map(|v| v.iter().map(|&x| x as usize).collect())
                .ok_or_else(|| bad(format!("{name}: no unsigned \"{key}\" column")))
        };
        let types = |name: &str| -> Result<(&Block, Vec<String>), IrError> {
            let block = frame
                .get(name)
                .ok_or_else(|| bad(format!("the frame has no {name} block")))?;
            let col = block
                .get("type")
                .and_then(|c| c.get::<String>())
                .ok_or_else(|| bad(format!("{name}: no string \"type\" column")))?;
            Ok((block, col.iter().cloned().collect()))
        };
        let (bonds, bond_type) = types(BONDS)?;
        let (angles, angle_type) = types(ANGLES)?;
        let (dihedrals, dihedral_type) = types(DIHEDRALS)?;
        let (atoms, atom_type) = types(ATOMS)?;
        let charge: Option<Vec<F>> = atoms
            .get("charge")
            .and_then(|c| c.get::<F>())
            .map(|v| v.iter().copied().collect());
        let specials = SpecialPairs::of(frame)
            .map_err(bad)?
            .ok_or_else(|| bad("the frame has no pairs block".into()))?;
        if let Some(p) = specials.rows().iter().find(|p| p.has_parameters()) {
            return Err(bad(format!(
                "the pair {}-{} states its own parameters; a pair with an override follows \
                 no convention",
                p.i, p.j
            )));
        }
        let one_four: std::collections::HashSet<(usize, usize)> = specials
            .rows()
            .iter()
            .filter(|p| p.n_bonds == 3)
            .map(|p| (p.i, p.j))
            .collect();

        let bond_style = self
            .get_style("bond", "harmonic")
            .ok_or_else(|| bad("this force field has no `bond harmonic` style".into()))?;
        let angle_style = self
            .get_style("angle", "harmonic")
            .ok_or_else(|| bad("this force field has no `angle harmonic` style".into()))?;
        let dihedral_style = self
            .get_style("dihedral", "periodic")
            .ok_or_else(|| bad("this force field has no `dihedral periodic` style".into()))?;
        let number = |style: &crate::ff::forcefield::Style, type_: &str, key: &str| {
            style
                .type_params(type_)
                .and_then(|p| p.get(key))
                .and_then(|v| v.as_num())
                .ok_or_else(|| {
                    bad(format!(
                        "`{} {}` has no {key} for the row '{type_}'",
                        style.category(),
                        style.name()
                    ))
                })
        };

        let (bi, bj) = (index(bonds, BONDS, ATOMI)?, index(bonds, BONDS, ATOMJ)?);
        let mut bond_row: HashMap<(usize, usize), usize> = HashMap::new();
        for (r, (&a, &b)) in bi.iter().zip(&bj).enumerate() {
            bond_row.insert((a.min(b), a.max(b)), r);
        }
        let (ai, aj, ak) = (
            index(angles, ANGLES, ATOMI)?,
            index(angles, ANGLES, ATOMJ)?,
            index(angles, ANGLES, "atomk")?,
        );
        let mut angle_row: HashMap<(usize, usize, usize), usize> = HashMap::new();
        for r in 0..ai.len() {
            angle_row.insert((ai[r].min(ak[r]), aj[r], ai[r].max(ak[r])), r);
        }
        let quad: Vec<[usize; 4]> = {
            let cols = [
                index(dihedrals, DIHEDRALS, ATOMI)?,
                index(dihedrals, DIHEDRALS, ATOMJ)?,
                index(dihedrals, DIHEDRALS, "atomk")?,
                index(dihedrals, DIHEDRALS, "atoml")?,
            ];
            (0..cols[0].len())
                .map(|r| [cols[0][r], cols[1][r], cols[2][r], cols[3][r]])
                .collect()
        };
        let ends = |q: &[usize; 4]| (q[0].min(q[3]), q[0].max(q[3]));
        let mut share: HashMap<(usize, usize), usize> = HashMap::new();
        for q in quad.iter().filter(|q| one_four.contains(&ends(q))) {
            *share.entry(ends(q)).or_default() += 1;
        }

        // One pair potential per distinct (types, charges) of a 1-4 pair.
        type Key = (String, String, u64, u64);
        let mut priced: HashMap<Key, [crate::ff::potential::Potentials; 2]> = HashMap::new();
        let pair_only = |ff: &ForceField| -> Result<ForceField, IrError> {
            let mut one = ff.empty_like();
            for style in ff.get_styles("pair") {
                let s = one
                    .def_style("pair", style.name(), style.params().clone())
                    .map_err(|e| bad(e.to_string()))?;
                for (name, e, params) in style.type_rows() {
                    s.def_type(name, &e, params.clone())
                        .map_err(|e| bad(e.to_string()))?;
                }
            }
            Ok(one)
        };
        let (own_pairs, reference_pairs) = (pair_only(self)?, pair_only(reference)?);
        let two_atoms = |i: usize, l: usize| -> Result<Frame, IrError> {
            let insert = |block: &mut Block, key: &str, col: ndarray::ArrayD<F>| {
                block.insert(key, col, None).map_err(|e| bad(e.to_string()))
            };
            let mut a = Block::new();
            insert(&mut a, "x", Array1::from_vec(vec![0.0, 3.0]).into_dyn())?;
            insert(&mut a, "y", Array1::from_vec(vec![0.0, 0.0]).into_dyn())?;
            insert(&mut a, "z", Array1::from_vec(vec![0.0, 0.0]).into_dyn())?;
            a.insert(
                "type",
                Array1::from_vec(vec![atom_type[i].clone(), atom_type[l].clone()]).into_dyn(),
                None,
            )
            .map_err(|e| bad(e.to_string()))?;
            if let Some(q) = &charge {
                insert(
                    &mut a,
                    "charge",
                    Array1::from_vec(vec![q[i], q[l]]).into_dyn(),
                )?;
            }
            let mut p = Block::new();
            for (key, v) in [(ATOMI, 0), (ATOMJ, 1), ("n_bonds", 3)] {
                p.insert(key, Array1::from_vec(vec![v as Idx]).into_dyn(), None)
                    .map_err(|e| bad(e.to_string()))?;
            }
            let mut f = Frame::new();
            f.insert(ATOMS, a);
            f.insert(PAIRS, p);
            Ok(f)
        };

        let phi: Vec<F> = (0..PHI_POINTS)
            .map(|p| 2.0 * PI * p as F / PHI_POINTS as F)
            .collect();
        let mut series: BTreeMap<&str, (Vec<F>, usize)> = BTreeMap::new();
        for t in &dihedral_type {
            series
                .entry(t)
                .or_insert_with(|| (vec![0.0; ORDERS + 1], 0))
                .1 += 1;
        }
        let mut bond_g: Vec<F> = vec![0.0; bi.len()];
        let mut angle_g: Vec<F> = vec![0.0; ai.len()];
        let mut residual = OneFourResidual::default();
        let (mut lost_sq, mut bond_sq, mut angle_sq, mut rows_folded) = (0.0, 0.0, 0.0, 0usize);

        for (row, q) in quad.iter().enumerate() {
            let pair = ends(q);
            let Some(&paths) = share.get(&pair) else {
                continue;
            };
            let [i, j, k, l] = *q;
            let bond_of = |a: usize, b: usize| {
                bond_row.get(&(a.min(b), a.max(b))).copied().ok_or_else(|| {
                    bad(format!(
                        "dihedral row {row}: atoms {a} and {b} share no bond row"
                    ))
                })
            };
            let angle_of = |a: usize, b: usize, c: usize| {
                angle_row
                    .get(&(a.min(c), b, a.max(c)))
                    .copied()
                    .ok_or_else(|| bad(format!("dihedral row {row}: no angle row {a}-{b}-{c}")))
            };
            let b_rows = [bond_of(i, j)?, bond_of(j, k)?, bond_of(k, l)?];
            let a_rows = [angle_of(i, j, k)?, angle_of(j, k, l)?];
            let r = [
                number(bond_style, &bond_type[b_rows[0]], "r0")?,
                number(bond_style, &bond_type[b_rows[1]], "r0")?,
                number(bond_style, &bond_type[b_rows[2]], "r0")?,
            ];
            let t = [
                number(angle_style, &angle_type[a_rows[0]], "theta0")?.to_radians(),
                number(angle_style, &angle_type[a_rows[1]], "theta0")?.to_radians(),
            ];
            let (qi, ql) = charge.as_ref().map_or((0.0, 0.0), |c| (c[i], c[l]));
            let key: Key = (
                atom_type[i].clone(),
                atom_type[l].clone(),
                qi.to_bits(),
                ql.to_bits(),
            );
            if !priced.contains_key(&key) {
                let f = two_atoms(i, l)?;
                let compile = |ff: &ForceField| {
                    PotentialCompiler::new(ff)
                        .compile(&f)
                        .map_err(|e| bad(format!("the 1-4 pair {i}-{l}: {e}")))
                };
                priced.insert(
                    key.clone(),
                    [compile(&reference_pairs)?, compile(&own_pairs)?],
                );
            }
            let [of_reference, of_self] = &priced[&key];
            // D and dD/dr at a separation.
            let difference = |sep: F| -> (F, F) {
                let x = [0.0, 0.0, 0.0, sep, 0.0, 0.0];
                let mut one = Accumulator::new(6);
                of_reference.evaluate(&x, &mut one);
                let mut two = Accumulator::new(6);
                of_self.evaluate(&x, &mut two);
                // forces[3] = −dE/dx of the second atom = −dE/dr.
                (
                    one.energy() - two.energy(),
                    -(one.forces()[3] - two.forces()[3]),
                )
            };
            let (s1, c1) = t[0].sin_cos();
            let (s2, c2) = t[1].sin_cos();
            let scale = 1.0 / paths as F;
            let mut d = vec![0.0; PHI_POINTS];
            let mut g = vec![[0.0; 5]; PHI_POINTS];
            for (p, &angle) in phi.iter().enumerate() {
                let (sp, cp) = angle.sin_cos();
                // i = (r₀ cos θ₁, r₀ sin θ₁, 0), j = 0, k = (r₁, 0, 0),
                // l = (r₁ − r₂ cos θ₂, r₂ sin θ₂ cos φ, r₂ sin θ₂ sin φ): φ = 0 is cis.
                let a = r[1] - r[2] * c2 - r[0] * c1;
                let b = r[2] * s2 * cp - r[0] * s1;
                let c = r[2] * s2 * sp;
                let sep = (a * a + b * b + c * c).sqrt();
                let (e, de) = difference(sep);
                d[p] = e * scale;
                let de = de * scale / sep;
                g[p] = [
                    de * (-c1 * a - s1 * b),
                    de * a,
                    de * (-c2 * a + s2 * cp * b + s2 * sp * c),
                    de * (r[0] * s1 * a - r[0] * c1 * b),
                    de * (r[2] * s2 * a + r[2] * c2 * cp * b + r[2] * c2 * sp * c),
                ];
            }
            let mean = |f: &dyn Fn(usize) -> F| (0..PHI_POINTS).map(f).sum::<F>() / PHI_POINTS as F;
            let constant = mean(&|p| d[p]);
            let coefficient: Vec<F> = (1..=ORDERS)
                .map(|n| 2.0 * mean(&|p| d[p] * (n as F * phi[p]).cos()))
                .collect();
            lost_sq += mean(&|p| {
                let fit = constant
                    + (1..=ORDERS)
                        .map(|n| coefficient[n - 1] * (n as F * phi[p]).cos())
                        .sum::<F>();
                (d[p] - fit).powi(2)
            });
            let entry = series
                .get_mut(dihedral_type[row].as_str())
                .expect("counted");
            for n in 1..=ORDERS {
                entry.0[n] += coefficient[n - 1];
                // The constant a signed-cosine form implies: Σ (−1)ⁿ⁺¹ aₙ.
                entry.0[0] += if n % 2 == 1 {
                    coefficient[n - 1]
                } else {
                    -coefficient[n - 1]
                };
            }
            for m in 0..5 {
                let average = mean(&|p| g[p][m]);
                let spread = mean(&|p| (g[p][m] - average).powi(2));
                if m < 3 {
                    bond_g[b_rows[m]] += average;
                    bond_sq += spread / 3.0;
                } else {
                    angle_g[a_rows[m - 3]] += average;
                    angle_sq += spread / 2.0;
                }
            }
            rows_folded += 1;
        }
        residual.folded = share.len();
        residual.unfolded = one_four.len() - share.len();
        if rows_folded > 0 {
            residual.unrepresented_rms = (lost_sq / rows_folded as F).sqrt();
            residual.bond_strain_rms = (bond_sq / rows_folded as F).sqrt();
            residual.angle_strain_rms = (angle_sq / rows_folded as F).sqrt();
        }

        let mut out = self.clone();
        let set = |out: &mut ForceField, category: &str, type_: &str, key: &str, v: F| {
            out.get_style_mut(category, "harmonic")
                .expect("a style of the copy")
                .set_type_param(type_, key, v);
        };
        // Bonds and angles: the mean gradient over the rows of a type.
        let mut by_type = |category: &'static str,
                           style: &crate::ff::forcefield::Style,
                           type_of: &[String],
                           gradient: &[F],
                           key: &'static str,
                           degrees: bool|
         -> Result<(), IrError> {
            let mut sums: BTreeMap<&str, (F, usize)> = BTreeMap::new();
            for (t, &g) in type_of.iter().zip(gradient) {
                let e = sums.entry(t).or_default();
                e.0 += g;
                e.1 += 1;
            }
            for (type_, (sum, count)) in sums {
                let g = sum / count as F;
                if g == 0.0 {
                    continue;
                }
                let stiffness = number(style, type_, "k")?;
                if stiffness.is_nan() || stiffness <= 0.0 {
                    return Err(bad(format!(
                        "`{category} harmonic` row '{type_}' has k = {stiffness}; its \
                         equilibrium value cannot take a gradient"
                    )));
                }
                let shift = -g / (2.0 * stiffness);
                let shift = if degrees { shift.to_degrees() } else { shift };
                let value = number(style, type_, key)? + shift;
                set(&mut out, category, type_, key, value);
                residual.shifts.push(ShiftedParam {
                    category: category.to_owned(),
                    type_: type_.to_owned(),
                    param: key.to_owned(),
                    shift,
                });
            }
            Ok(())
        };
        by_type("bond", bond_style, &bond_type, &bond_g, "r0", false)?;
        by_type("angle", angle_style, &angle_type, &angle_g, "theta0", true)?;

        for (type_, (sum, count)) in series {
            if sum.iter().all(|&a| a == 0.0) {
                continue;
            }
            let add: Vec<F> = sum.iter().map(|a| a / count as F).collect();
            let row = dihedral_style
                .type_params(type_)
                .ok_or_else(|| bad(format!("`dihedral periodic` has no row '{type_}'")))?;
            let own = PeriodicForm::from_params(row)
                .and_then(|form| form.to_series())
                .map_err(|e| bad(format!("`dihedral periodic` row '{type_}': {e}")))?;
            let shift = add[1..].iter().fold(0.0, |m: F, a| m.max(a.abs()));
            let moved = own + FourierSeries::new(add, Vec::new());
            let ends: Vec<String> = dihedral_style.type_endpoints(type_).unwrap_or_default();
            let ends: Vec<&str> = ends.iter().map(String::as_str).collect();
            let style = out
                .get_style_mut("dihedral", "periodic")
                .expect("a style of the copy");
            let spec = self.registry().with(|r| {
                r.style("dihedral", "periodic")
                    .map(|(spec, _)| spec.clone())
            });
            let params = super::carry_annotations(
                row,
                spec.as_ref(),
                PeriodicForm::from_series(&moved).to_params(),
            );
            style.del_type(type_);
            style
                .def_type(type_, &ends, params)
                .map_err(|e| bad(e.to_string()))?;
            residual.shifts.push(ShiftedParam {
                category: "dihedral".to_owned(),
                type_: type_.to_owned(),
                param: "series".to_owned(),
                shift,
            });
        }
        Ok((out, residual))
    }
}
