//! The OPLS typing table as read from OpenMM XML.

/// One-type OPLS XML whose `opls_a` carries the given `overrides`
/// attribute (none when `None`).
fn one_type_xml(overrides: Option<&str>) -> String {
    let overrides = overrides.map_or(String::new(), |o| format!(r#" overrides="{o}""#));
    format!(
        r#"<ForceField name="OPLS-AA" combining_rule="geometric">
  <AtomTypes>
    <Type name="opls_a" class="CT" element="C" mass="12.011" def="[#6]"{overrides}/>
  </AtomTypes>
  <NonbondedForce coulomb14scale="0.5" lj14scale="0.5">
    <Atom type="opls_a" charge="0.0" sigma="0.35" epsilon="0.276144"/>
  </NonbondedForce>
</ForceField>"#
    )
}

/// The OPLS typing reader refuses a dangling override: `opls_a` overrides
/// `opls_missing`, which the XML never declares, so no table — and so no
/// typifier — is built, and the error names both. The same XML without
/// the attribute builds.
#[test]
fn a_dangling_override_refuses_the_typing_table() {
    use crate::io::openmm_xml::OpenmmXmlReader;
    let reader = OpenmmXmlReader::new();
    reader
        .read_opls_typifier(one_type_xml(None).as_bytes())
        .expect("the XML without the override builds");
    let Err(e) = reader.read_opls_typifier(one_type_xml(Some("opls_missing")).as_bytes()) else {
        panic!("a dangling override must refuse the table");
    };
    let e = e.to_string();
    assert!(e.contains("opls_a"), "err names the overriding type: {e}");
    assert!(e.contains("opls_missing"), "err names the absent type: {e}");
}
