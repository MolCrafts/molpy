//! Specialize a registered radial expression for LAMMPS's LEPTON package.
use crate::ff::forcefield::Style;
use crate::ff::ir::expression::{BinOp, Definition, Expr, Input, Parsed, compile_style};
use crate::ff::ir::{
    PairRole, ParamDimension, ParamKind, ParamSource, SpecialClass, StyleSpec, UnitScale,
};
use crate::ff::potential::form_kernel::PairRows;
use crate::io::writer::ForceFieldWriteError;

pub(super) fn write(
    lines: &mut Vec<String>,
    style: &Style,
    spec: &StyleSpec,
    labels: &[String],
    units: &UnitScale,
    coul_args: Option<&str>,
    skip_style: bool,
) -> Result<(), ForceFieldWriteError> {
    let refuse = |reason: &str| format!("pair/{}: LAMMPS LEPTON {reason}", style.name());
    if spec.source != ParamSource::TypeRows
        || spec.special_class() != SpecialClass::Vdw
        || spec.pair_role() != PairRole::Dispersion
        || !spec.force_is_gradient
    {
        return Err(refuse(
            "requires a type-row dispersion expression with LJ scaling and a conservative force",
        )
        .into());
    }
    if spec
        .params
        .iter()
        .any(|p| p.indexed || p.kind != ParamKind::Scalar)
    {
        return Err(refuse("requires scalar, unindexed type parameters").into());
    }
    let raw = style.defs().kernel_type_params()?;
    let refs = raw.iter().map(|(k, p)| (k.as_str(), p)).collect::<Vec<_>>();
    let (globals, gathered) = spec.gather(style.params(), &refs)?;
    // An undeclared cutoff in a parameter bag does not truncate the native form.
    if spec.style_param("cutoff").is_none() {
        return Err(refuse("requires a declared finite radial cutoff").into());
    }
    let cutoff = globals
        .get("cutoff")
        .and_then(|v| v.as_num())
        .filter(|r| r.is_finite() && *r > 0.0)
        .ok_or_else(|| refuse("requires a finite positive cutoff"))?;
    let cutoff = units.apply(cutoff, ParamDimension::LENGTH);
    let params = spec
        .params
        .iter()
        .map(|p| p.name.as_ref())
        .collect::<Vec<_>>();
    let styles = spec
        .style_params
        .iter()
        .filter(|p| p.kind == ParamKind::Scalar)
        .map(|p| p.name.as_ref())
        .collect::<Vec<_>>();
    let compiled = compile_style(
        "pair",
        &params,
        &styles,
        spec.expression.as_deref().unwrap(),
    )
    .map_err(|e| refuse(&e.to_string()))?;
    if compiled
        .inputs()
        .iter()
        .any(|i| matches!(i, Input::Charge(_)))
    {
        return Err(refuse("cannot bind per-particle charges in a static pair_coeff").into());
    }
    let refs = gathered
        .iter()
        .map(|(k, p)| (k.as_str(), p))
        .collect::<Vec<_>>();
    let rows = PairRows::new(spec, &compiled.variables(), &globals, &refs)?;
    let pairs = rows.pair_names();
    let own = refs
        .iter()
        .copied()
        .collect::<std::collections::HashMap<_, _>>();
    let mut template = compiled.parsed().clone();
    // LAMMPS substitutes v_name before handing the string to Lepton. Use
    // free identifiers for local definitions that its scanner could consume.
    let mut serial = 0;
    for def in compiled
        .parsed()
        .defs()
        .iter()
        .filter(|d| d.name.contains("v_") || d.name.ends_with('v'))
    {
        let name = loop {
            let candidate = format!("molpy{serial}");
            serial += 1;
            if !compiled.variables().contains(&candidate)
                && !template.defs().iter().any(|d| d.name == candidate)
            {
                break candidate;
            }
        };
        let renamed = Expr::var(&name);
        let definitions = template
            .defs()
            .iter()
            .map(|d| Definition {
                name: if d.name == def.name {
                    name.clone()
                } else {
                    d.name.clone()
                },
                expr: d.expr.substitute(&def.name, &renamed),
            })
            .collect();
        template = Parsed::from_tree(template.main().substitute(&def.name, &renamed), definitions);
    }
    let length = units.apply(1.0, ParamDimension::LENGTH);
    if length != 1.0 {
        template = template.substitute(
            "r",
            &Expr::bin(BinOp::Div, Expr::var("r"), Expr::num(length)),
        );
    }
    let energy = units.apply(1.0, ParamDimension::ENERGY);
    if energy != 1.0 {
        template = Parsed::from_tree(
            Expr::bin(BinOp::Mul, Expr::num(energy), template.main().clone()),
            template.defs().to_vec(),
        );
    }
    let overlay = if coul_args.is_some() { " lepton" } else { "" };
    if !skip_style {
        lines.push(match coul_args {
            Some(c) => format!("pair_style hybrid/overlay lepton {cutoff} coul/cut {c}\n"),
            None => format!("pair_style lepton {cutoff}\n"),
        });
    }
    for (i, a) in labels.iter().enumerate() {
        for b in &labels[i..] {
            let mut formula = template.clone();
            let values = rows.resolve(a, b)?;
            for input in compiled.inputs() {
                let val = match input {
                    Input::StyleParam(name) => globals.get(name).and_then(|v| v.as_num()),
                    Input::Param(name) => pairs.iter().position(|n| n == name).map(|n| values[n]),
                    Input::SelfParam { name, atom } => own
                        .get(if *atom == 1 { a.as_str() } else { b.as_str() })
                        .and_then(|p| p.get(name))
                        .and_then(|v| v.as_num()),
                    Input::Charge(_) => unreachable!("per-particle charges refused above"),
                }
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    refuse(&format!(
                        "cannot bind finite {} for {{{a}, {b}}}",
                        input.spelling()
                    ))
                })?;
                formula = formula.substitute(&input.spelling(), &Expr::num(val));
            }
            lines.push(format!("pair_coeff {a} {b}{overlay} \"{formula}\"\n"));
        }
    }
    if coul_args.is_some() {
        lines.push("pair_coeff * * coul/cut\n".to_owned());
    }
    lines.push("\n".to_owned());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::forcefield::ForceField;
    use crate::ff::ir::{ParamCombination, ParamSpec, Params};

    // Test the formulas the engine actually receives. The same two self rows
    // contribute to the mixed value and to the separate endpoint parameters.
    #[test]
    fn mixed_and_overridden_pairs_keep_their_self_values_and_units() {
        let spec = StyleSpec::new("pair", "expression")
            .params(vec![
                ParamSpec::new("k", ParamDimension::ENERGY).mix(ParamCombination::Arithmetic),
            ])
            .style_params(vec![ParamSpec::new("cutoff", ParamDimension::LENGTH)])
            .expression("k*r+(k1+k2)");
        let mut ff = ForceField::new("expression");
        let style = ff
            .def_style("pair", "expression", Params::from_iter([("cutoff", 8.0)]))
            .unwrap();
        let labels = ["A".to_owned(), "B".to_owned()];
        for (name, value) in [("A", 2.0), ("B", 6.0)] {
            style
                .def_type(name, &[name], Params::from_iter([("k", value)]))
                .unwrap();
        }
        let units = UnitScale::new(4.0, 0.5, 1.0, 1.0);
        for (explicit, expected) in [(false, "4"), (true, "9")] {
            if explicit {
                style
                    .def_type("cross", &["B", "A"], Params::from_iter([("k", 9.0)]))
                    .unwrap();
            }
            let mut lines = Vec::new();
            write(&mut lines, style, &spec, &labels, &units, Some("6"), false).unwrap();
            assert_eq!(lines[0], "pair_style hybrid/overlay lepton 4 coul/cut 6\n");
            assert_eq!(
                lines[2],
                format!("pair_coeff A B lepton \"4*({expected}*(r/0.5)+(2+6))\"\n")
            );
            assert_eq!(lines[4], "pair_coeff * * coul/cut\n");
        }
        let variable = spec.clone().expression("inv_r;inv_r=1/r");
        let mut lines = vec![];
        write(
            &mut lines,
            style,
            &variable,
            &labels,
            &UnitScale::IDENTITY,
            None,
            false,
        )
        .unwrap();
        assert_eq!(lines[1], "pair_coeff A A \"molpy0; molpy0=1/r\"\n");
        let unbounded = spec.clone().style_params(vec![]);
        let error =
            write(&mut vec![], style, &unbounded, &labels, &units, None, false).unwrap_err();
        assert!(error.contains("declared finite radial cutoff"));
        let charge = spec.expression("q1*q2/r");
        let error = write(&mut vec![], style, &charge, &labels, &units, None, false).unwrap_err();
        assert!(error.contains("per-particle charges"));
    }
}
