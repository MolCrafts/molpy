//! [`Parmchk`] bound to a GAFF table: what parmchk2 writes into the frcmod.

use std::collections::HashMap;

use molrs::core::NodeId;

use super::analog::Analogs;
use super::improper::{self, Walk};
use super::torsion::{self, Torsions};
use super::{GaffSet, dihedral_params_for, neighbours_of, slot_name};
use crate::ff::ir::Params;
use crate::ff::params::{PARMCHK, ParmDihedralRow};
use crate::ff::typifier::estimate::{Estimate, EstimateTerms, Gap, TypedMolecule};
use crate::ff::typifier::{BondedTerm, Parmchk, Provenance};

/// `value` as parmchk2 writes it into the frcmod, `%.<decimals>f`: the number
/// tleap reads back and prices. An estimate is a frcmod row, so its
/// parameters carry the frcmod's precision, not the analog's (`ne-s6` copies
/// `ne-sy`'s r₀ = 1.6723 and the frcmod says `1.672`).
pub(super) fn as_printed(value: f64, decimals: usize) -> f64 {
    format!("{value:.decimals$}")
        .parse()
        .expect("a formatted finite number parses")
}

/// `params` with each of `decimals`' keys [as parmchk2 prints it](as_printed).
fn as_frcmod(params: &Params, decimals: &[(&str, usize)]) -> Params {
    let mut out = params.clone();
    for &(key, places) in decimals {
        if let Some(value) = params.get(key).and_then(|v| v.as_num()) {
            out.set(key, as_printed(value, places));
        }
    }
    out
}

/// parmchk2's frcmod precision (`%8.2lf%8.3lf`): bond `k`, `r0`.
const FRCMOD_BOND: [(&str, usize); 2] = [("k", 2), ("r0", 3)];
/// parmchk2's frcmod precision (`%9.3lf%12.3lf`): angle `k`, θ₀.
const FRCMOD_ANGLE: [(&str, usize); 2] = [("k", 3), ("theta0", 3)];

/// A torsion row as parmchk2 writes it into the frcmod
/// (`%4d%9.3lf%14.3lf%16.3lf`: `IDIVF`, `PK`, phase, `PN`).
fn torsion_as_frcmod(row: &ParmDihedralRow) -> ParmDihedralRow {
    ParmDihedralRow {
        barrier: as_printed(row.barrier, 3),
        phase_deg: as_printed(row.phase_deg, 3),
        ..*row
    }
}

/// parmchk2 over one GAFF table.
#[derive(Debug)]
pub(super) struct ParmchkOver {
    pub set: GaffSet,
    pub options: Parmchk,
}

impl ParmchkOver {
    /// The torsion `types` from the table rows parmchk2 copied, its phases
    /// those of `types`' order.
    fn torsion(&self, types: &[String; 4], rows: &[&'static ParmDihedralRow]) -> Params {
        let table = self.set.table();
        let authored =
            [&rows[0].i, &rows[0].j, &rows[0].k, &rows[0].l].map(|slot| slot_name(&table, slot));
        let printed: Vec<ParmDihedralRow> = rows.iter().map(|row| torsion_as_frcmod(row)).collect();
        let printed: Vec<&ParmDihedralRow> = printed.iter().collect();
        Params::from_iter(dihedral_params_for(&printed, &authored, types))
    }
}

impl EstimateTerms for ParmchkOver {
    /// Run parmchk2 over the molecule. A torsion only a wildcard row covers has
    /// no frcmod row (`None`); an improper only a wildcard row covers has one,
    /// which copies that row and is no estimate.
    fn estimate(&self, molecule: &TypedMolecule, gaps: &[Gap]) -> Vec<Option<Estimate>> {
        if gaps.is_empty() {
            return Vec::new();
        }
        let table = self.set.table();
        let interned: HashMap<&str, &'static str> = table
            .masses
            .iter()
            .map(|row| (row.atom_type, row.atom_type))
            .collect();
        let intern = |name: &str| interned[name];
        let (order, neighbours) = neighbours_of(molecule.graph);
        let type_of: HashMap<NodeId, &'static str> = molecule
            .type_of
            .iter()
            .map(|(&atom, name)| (atom, intern(name)))
            .collect();
        let analogs = Analogs::new(
            &order,
            &neighbours,
            &type_of,
            table,
            &PARMCHK,
            self.set.empirical().table(),
        );
        let torsions = Torsions::new(&order, &neighbours, &type_of, table, &PARMCHK);
        let walk = Walk {
            order: &order,
            neighbours: &neighbours,
            type_of: &type_of,
        };
        let impropers = improper::parmchk2(&walk, table, &PARMCHK);

        let estimate = |term: &BondedTerm| -> Option<(&str, Params, Option<Provenance>)> {
            match term {
                BondedTerm::Bond(t) => {
                    let found = analogs.bond(t.each_ref().map(|n| intern(n)))?;
                    let params = as_frcmod(&found.params, &FRCMOD_BOND);
                    Some(("harmonic", params, Some(found.provenance.clone())))
                }
                BondedTerm::Angle(t) => {
                    let found = analogs.angle(t.each_ref().map(|n| intern(n)))?;
                    let params = as_frcmod(&found.params, &FRCMOD_ANGLE);
                    Some(("harmonic", params, Some(found.provenance.clone())))
                }
                BondedTerm::Dihedral(t) => {
                    let name = torsion::canonical(t.each_ref().map(|n| intern(n)));
                    let found = torsions.estimate(&name)?;
                    let params = self.torsion(t, &found.rows);
                    Some(("periodic", params, Some(found.provenance.clone())))
                }
                BondedTerm::Improper(t) => {
                    let row = impropers.get(&t.each_ref().map(|n| intern(n)))?;
                    Some(("periodic", row.printed(), row.provenance()))
                }
            }
        };
        gaps.iter()
            .map(|gap| {
                let (style, params, provenance) = estimate(&gap.term)?;
                Some(Estimate {
                    style: style.to_owned(),
                    ends: gap
                        .term
                        .endpoints()
                        .into_iter()
                        .map(str::to_owned)
                        .collect(),
                    params,
                    provenance,
                })
            })
            .collect()
    }

    fn max_penalty(&self) -> Option<f64> {
        self.options.max_penalty()
    }
}
