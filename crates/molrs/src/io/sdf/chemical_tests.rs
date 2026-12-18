use super::codec::read_sdf;
use crate::core::{Atomistic, Element, FrameAccess, keys};

fn atom(z: &str, mass: i8, charge: u8, map: u16) -> String {
    format!(
        "    0.0000    0.0000    0.0000 {z:<3}{mass:>2}{charge:>3}  0  0  0  0  0  0  0{map:>3}  0  0\n"
    )
}

fn record(bond: &str, properties: &str) -> String {
    let oxygen = atom("O", 2, 5, 12);
    let carbon = atom("C", 0, 4, 7);
    format!(
        "molecule\n                    3D\n\n  2  1  0  0  0  0            999 V2000\n\
         {oxygen}{carbon}{bond}\n{properties}M  END\n>  <remarks>\nM  CHG  1   2   3\n\n$$$$\n"
    )
}

#[test]
fn atom_fields_reach_the_graph_and_sd_data_cannot_change_charge() {
    let mut frame = read_sdf(record("  1  2  1", "").as_bytes()).unwrap();
    assert_eq!(
        frame.meta.get("sdf_dimension").unwrap().as_str(),
        Some("3D")
    );
    Element::fill_atomic_numbers(&mut frame).unwrap();
    let graph = Atomistic::from_frame(&frame).unwrap();
    let mut atoms = graph.atoms();
    let (_, o) = atoms.next().unwrap();
    let (_, c) = atoms.next().unwrap();
    assert_eq!(o.get_int(keys::ATOM_MAP), Some(12));
    assert_eq!(c.get_int(keys::ATOM_MAP), Some(7));
    assert_eq!(o.get_int(keys::ISOTOPE), Some(18));
    assert_eq!(o.formal_charge(), -1);
    assert_eq!(c.formal_charge(), 0);
    assert_eq!(c.get_int("sdf_radical"), Some(2));
}

#[test]
fn property_lists_replace_the_atom_block_and_accumulate_across_records() {
    let data = record(
        "  1  2  2",
        "M  CHG  1   2   1\nM  CHG  1   1  -2\nM  ISO  1   2  13\nM  RAD  1   1   3\n",
    );
    let frame = read_sdf(data.as_bytes()).unwrap();
    let column = |name| frame.column("atoms", name).unwrap();
    let vals = |name| {
        column(name)
            .get::<u64>()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>()
    };
    assert_eq!(vals("atom_map"), [12, 7]);
    assert_eq!(vals("isotope"), [0, 13]);
    let radical = column("sdf_radical").get::<i32>().unwrap();
    assert_eq!([radical[[0]], radical[[1]]], [3, 0]);
    let charges = column("formal_charge").get::<i64>().unwrap();
    assert_eq!([charges[[0]], charges[[1]]], [-2, 1]);
}

#[test]
fn refuses_bad_order_atom_references_and_malformed_properties() {
    for bond in ["  1  2  0", "  1  2  5", "  1  1  1", "  2  3  1"] {
        assert!(read_sdf(record(bond, "").as_bytes()).is_err(), "{bond}");
    }
    for property in [
        "M  CHG  2   2   1\n",
        "M  CHG  1   3   1\n",
        "M  ISO  1   0  12\n",
        "M  RAD  1   1   4\n",
        "M  ISO  1   2  -1\n",
    ] {
        assert!(
            read_sdf(record("  1  2  1", property).as_bytes()).is_err(),
            "{property}"
        );
    }
}

#[test]
fn v3000_uses_atom_identifiers_and_reads_continued_lines() {
    let s = "name\n                    2D\n\n  0  0  0  0  0  0            999 V3000\n\
             M  V30 BEGIN CTAB\nM  V30 COUNTS 2 1 0 0 0\nM  V30 BEGIN ATOM\n\
             M  V30 11 C 0 0 0 2 MASS=13\nM  V30 7 O 1 0 0 1 CHG=-1 -\n\
             M  V30 RAD=2\nM  V30 END ATOM\nM  V30 BEGIN BOND\n\
             M  V30 1 1 7 11\nM  V30 END BOND\nM  V30 END CTAB\nM  END\n";
    let frame = read_sdf(s.as_bytes()).unwrap();
    assert_eq!(
        frame.meta.get("sdf_dimension").unwrap().as_str(),
        Some("2D")
    );
    let value =
        |block, name, row: usize| frame.column(block, name).unwrap().get::<u64>().unwrap()[[row]];
    assert_eq!(value("atoms", "isotope", 0), 13);
    assert_eq!(value("atoms", "atom_map", 1), 1);
    assert_eq!(
        frame
            .column("atoms", "sdf_radical")
            .unwrap()
            .get::<i32>()
            .unwrap()[[1]],
        2
    );
    assert_eq!(value("bonds", "atomi", 0), 1);
    assert_eq!(value("bonds", "atomj", 0), 0);
    assert_eq!(
        frame
            .column("atoms", "formal_charge")
            .unwrap()
            .get::<i64>()
            .unwrap()[[1]],
        -1
    );
    for bad in [
        s.replace("1 1 7 11", "1 1 7 22"),
        s.replace("7 O", "11 O"),
        s.replace("MASS=13", "MASS=-1"),
        s.replace("1 1 7 11", "1 8 7 11"),
        s.replace("2 1 0 0 0", "3 1 0 0 0"),
    ] {
        assert!(read_sdf(bad.as_bytes()).is_err());
    }
}
