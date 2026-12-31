//! Tests of the `.edr` reader, on files assembled here word by word as
//! `enxio.cpp` writes them, with hand-written numbers.

use super::*;
use crate::io::xdr::{encode_f32, encode_f64, encode_i32, encode_i64, encode_string};

/// The names section of `terms` (name, unit).
fn names_section(terms: &[(&str, &str)]) -> Vec<u8> {
    let mut b = Vec::new();
    encode_i32(&mut b, NAMES_MAGIC).unwrap();
    encode_i32(&mut b, VERSION).unwrap();
    encode_i32(&mut b, terms.len() as i32).unwrap();
    for (name, unit) in terms {
        encode_string(&mut b, name).unwrap();
        encode_string(&mut b, unit).unwrap();
    }
    b
}

fn real(b: &mut Vec<u8>, is_double: bool, v: f64) {
    if is_double {
        encode_f64(b, v).unwrap();
    } else {
        encode_f32(b, v as f32).unwrap();
    }
}

/// One frame as `do_eheader` + `do_enx` write it.
struct Frame<'a> {
    step: i64,
    time: f64,
    energies: &'a [f64],
    /// `nsum`: above 0, each energy carries its two sums.
    nsum: i32,
    /// Per block, its sub-blocks' (XDR type, count); each value is written
    /// as the type's width of zero bytes.
    blocks: &'a [&'a [(i32, usize)]],
}

fn frame_bytes(b: &mut Vec<u8>, is_double: bool, f: &Frame) {
    let real_size = if is_double { 8 } else { 4 };
    real(b, is_double, -2e10);
    encode_i32(b, FRAME_MAGIC).unwrap();
    encode_i32(b, VERSION).unwrap();
    encode_f64(b, f.time).unwrap();
    encode_i64(b, f.step).unwrap();
    encode_i32(b, f.nsum).unwrap();
    encode_i64(b, 1).unwrap(); // nsteps
    encode_f64(b, 0.002).unwrap(); // dt
    encode_i32(b, f.energies.len() as i32).unwrap();
    encode_i32(b, 0).unwrap(); // reserved
    encode_i32(b, f.blocks.len() as i32).unwrap();
    for (id, subs) in f.blocks.iter().enumerate() {
        encode_i32(b, id as i32).unwrap();
        encode_i32(b, subs.len() as i32).unwrap();
        for (kind, n) in subs.iter() {
            encode_i32(b, *kind).unwrap();
            encode_i32(b, *n as i32).unwrap();
        }
    }
    encode_i32(b, (f.energies.len() * 4 * real_size) as i32).unwrap();
    encode_i32(b, 0).unwrap();
    encode_i32(b, 0).unwrap();
    for &e in f.energies {
        real(b, is_double, e);
        if f.nsum > 0 {
            real(b, is_double, 99.0);
            real(b, is_double, 99.0);
        }
    }
    for subs in f.blocks {
        for (kind, n) in subs.iter() {
            let width = if matches!(kind, 2 | 3) { 8 } else { 4 };
            b.extend(std::iter::repeat_n(0u8, n * width));
        }
    }
}

const TERMS: [(&str, &str); 6] = [
    ("LJ (SR)", "kJ/mol"),
    ("Potential", "kJ/mol"),
    ("Temperature", "K"),
    ("Pressure", "bar"),
    ("Volume", "nm^3"),
    ("Density", "kg/m^3"),
];

fn two_frames(is_double: bool) -> Vec<u8> {
    let mut b = names_section(&TERMS);
    frame_bytes(
        &mut b,
        is_double,
        &Frame {
            step: 0,
            time: 0.0,
            energies: &[-50.0, -418.4, 300.0, 1.01325, 27.0, 998.0],
            nsum: 0,
            blocks: &[],
        },
    );
    frame_bytes(
        &mut b,
        is_double,
        &Frame {
            step: 500,
            time: 1.0,
            energies: &[-60.0, -460.24, 310.0, 2.0265, 27.5, 995.0],
            nsum: 500,
            blocks: &[&[(2, 3), (0, 2)], &[(3, 1)]],
        },
    );
    b
}

fn floats(block: &Block, key: &str) -> Vec<F> {
    block
        .get(key)
        .and_then(|c| c.get::<F>())
        .unwrap_or_else(|| panic!("no float column {key}"))
        .iter()
        .copied()
        .collect()
}

fn close(got: Vec<F>, want: &[F]) {
    assert_eq!(got.len(), want.len(), "{got:?} vs {want:?}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-6 * w.abs().max(1.0),
            "{got:?} vs {want:?}"
        );
    }
}

/// Single- and double-precision files read alike: each named term under
/// its thermo key, converted from GROMACS's units to `real` (kJ/mol →
/// kcal/mol 1/4.184, bar → atm 1/1.01325, nm³ → Å³ 1e3, kg/m³ → g/cm³
/// 1e-3, ps → fs 1e3), every other term GROMACS's. The second frame's sums
/// and blocks are skipped.
#[test]
fn each_frame_is_a_row_in_either_precision() {
    for is_double in [false, true] {
        let block = read_edr(two_frames(is_double).as_slice())
            .unwrap()
            .thermo_block("real")
            .unwrap();
        assert_eq!(
            block.keys().collect::<Vec<_>>(),
            [
                "step",
                "time",
                "temperature",
                "potential_energy",
                "pressure",
                "volume",
                "density",
                "LJ (SR)"
            ]
        );
        let steps: Vec<i64> = block
            .get("step")
            .and_then(|c| c.get::<i64>())
            .unwrap()
            .iter()
            .copied()
            .collect();
        assert_eq!(steps, [0, 500]);
        close(floats(&block, "time"), &[0.0, 1000.0]);
        close(floats(&block, "potential_energy"), &[-100.0, -110.0]);
        close(floats(&block, "temperature"), &[300.0, 310.0]);
        close(floats(&block, "pressure"), &[1.0, 2.0]);
        close(floats(&block, "volume"), &[27000.0, 27500.0]);
        close(floats(&block, "density"), &[0.998, 0.995]);
        close(floats(&block, "LJ (SR)"), &[-50.0, -60.0]);
    }
}

#[test]
fn a_file_of_names_only_has_no_rows() {
    let block = read_edr(names_section(&TERMS).as_slice())
        .unwrap()
        .thermo_block("openmm")
        .unwrap();
    assert_eq!(block.n_rows(), Some(0));
    assert!(block.contains_key("potential_energy"));
}

fn refused(bytes: &[u8]) -> String {
    let err = read_edr(bytes).unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
    err.to_string()
}

#[test]
fn what_is_no_version_5_edr_is_refused() {
    let mut not_edr = Vec::new();
    encode_i32(&mut not_edr, -1).unwrap();
    assert!(refused(&not_edr).contains("magic -1, not GROMACS's -55555"));

    let mut old = Vec::new();
    encode_i32(&mut old, 12).unwrap();
    assert!(refused(&old).contains("pre-4.0 energy file"));

    let mut v4 = names_section(&TERMS);
    v4[7] = 4; // the version int, big-endian
    assert!(refused(&v4).contains("version 4; this reader reads version 5"));

    let mut no_frame = names_section(&TERMS);
    no_frame.extend([0u8; 16]);
    assert!(refused(&no_frame).contains("no frame header"));
}

#[test]
fn a_truncated_file_is_refused_by_where_it_ends() {
    let names = names_section(&TERMS);
    assert!(refused(&names[..names.len() - 2]).contains("the energy names: truncated"));
    let whole = two_frames(false);
    assert!(refused(&whole[..whole.len() - 3]).contains("frame 1: truncated"));
}

#[test]
fn a_frame_that_disagrees_with_the_names_is_refused() {
    let mut fewer = names_section(&TERMS);
    let frame = Frame {
        step: 0,
        time: 0.0,
        energies: &[1.0],
        nsum: 0,
        blocks: &[],
    };
    frame_bytes(&mut fewer, false, &frame);
    assert!(refused(&fewer).contains("frame 0: 1 terms, the names section 6"));

    let mut chars = names_section(&[("Potential", "kJ/mol")]);
    let frame = Frame {
        energies: &[1.0],
        blocks: &[&[(4, 8)]],
        ..frame
    };
    frame_bytes(&mut chars, false, &frame);
    assert!(refused(&chars).contains("a block of characters or strings"));
}

#[test]
fn a_named_term_in_another_unit_is_refused() {
    let bytes = names_section(&[("Pressure", "atm")]);
    assert!(refused(&bytes).contains("`Pressure` is in `atm`, not the `bar` GROMACS writes it in"));
}

#[test]
fn units_it_cannot_be_stated_in_are_refused() {
    for units in ["lj", "furlongs"] {
        let err = read_edr(two_frames(false).as_slice())
            .unwrap()
            .thermo_block(units)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput, "{err}");
    }
}

#[test]
fn chunks_preserve_precision_and_eof() {
    for double in [false, true] {
        let mut reader = EdrReader::new(Cursor::new(two_frames(double))).unwrap();
        assert!(reader.read_chunk(0).is_err());
        assert_eq!(reader.read_chunk(1).unwrap().series.steps, [0]);
        assert_eq!(reader.read_chunk(3).unwrap().series.steps, [500]);
        assert!(reader.read_chunk(1).unwrap().series.steps.is_empty());
    }
}
