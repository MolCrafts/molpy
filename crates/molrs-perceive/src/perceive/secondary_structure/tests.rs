use super::dssp::{hbonds, labels_from_hbonds};
use super::*;

use SecondaryStructure::{Coil as C, Helix as Hx, Strand as St, Turn as Tn};

fn sub(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn unit(a: [F; 3]) -> [F; 3] {
    let l = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / l, a[1] / l, a[2] / l]
}

/// The atom bonded to `c` at `length` Å, angle b–c–new `angle`° and
/// dihedral a–b–c–new `torsion`° (natural extension reference frame).
fn place(a: [F; 3], b: [F; 3], c: [F; 3], length: F, angle: F, torsion: F) -> [F; 3] {
    let bc = unit(sub(c, b));
    let n = unit(cross(sub(b, a), bc));
    let m = cross(n, bc);
    let (theta, tau) = (angle.to_radians(), torsion.to_radians());
    let d = [
        -length * theta.cos(),
        length * theta.sin() * tau.cos(),
        length * theta.sin() * tau.sin(),
    ];
    std::array::from_fn(|k| c[k] + d[0] * bc[k] + d[1] * m[k] + d[2] * n[k])
}

/// An ideal α helix of `len` residues: φ = −57.8°, ψ = −47.0°, ω = 180°,
/// Engh & Huber bond lengths and angles.
fn alpha_helix(len: usize) -> Vec<Backbone> {
    let (phi, psi, omega) = (-57.8, -47.0, 180.0);
    let mut n = [0.0, 0.0, 0.0];
    let mut ca = [1.458, 0.0, 0.0];
    let t = 111.2_f64.to_radians();
    let mut c = [ca[0] - 1.525 * t.cos(), 1.525 * t.sin(), 0.0];
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let o = place(n, ca, c, 1.231, 120.5, psi + 180.0);
        out.push(Backbone {
            n: Some(n),
            ca: Some(ca),
            c: Some(c),
            o: Some(o),
        });
        let next_n = place(n, ca, c, 1.329, 116.2, psi);
        let next_ca = place(ca, c, next_n, 1.458, 121.7, omega);
        let next_c = place(c, next_n, next_ca, 1.525, 111.2, phi);
        (n, ca, c) = (next_n, next_ca, next_c);
    }
    out
}

#[test]
fn consecutive_four_turns_make_an_alpha_helix() {
    // CO(i) → NH(i + 4) for every i: residues 1..=8 are H (each pair of
    // consecutive 4-turns at i − 1, i marks i..i + 3); the ends are not.
    let mut adj = vec![Vec::new(); 10];
    for (i, partners) in adj.iter_mut().enumerate().take(6) {
        partners.push(i + 4);
    }
    let mut expected = vec![C];
    expected.extend([Hx; 8]);
    expected.push(C);
    assert_eq!(labels_from_hbonds(&adj), expected);
}

#[test]
fn a_hairpin_ladder_makes_two_antiparallel_strands() {
    // 2 ⇄ 9 and 4 ⇄ 7 H-bonded both ways: bridges (2, 9), (4, 7), and
    // (3, 8) from Hbond(2, 9) with Hbond(7, 4); one ladder 2..=4 / 7..=9.
    // 4 → 7 is also a 3-turn, whose body 5, 6 is T.
    let mut adj = vec![Vec::new(); 12];
    adj[2].push(9);
    adj[9].push(2);
    adj[4].push(7);
    adj[7].push(4);
    assert_eq!(
        labels_from_hbonds(&adj),
        [C, C, St, St, St, Tn, Tn, St, St, St, C, C]
    );
}

#[test]
fn an_ideal_alpha_helix_has_every_i_to_i_plus_4_hbond() {
    let helix = alpha_helix(12);
    let adj = hbonds(&helix);
    for (i, partners) in adj.iter().enumerate().take(8) {
        assert!(partners.contains(&(i + 4)), "CO({i}) → NH({})", i + 4);
    }
    let mut expected = vec![C];
    expected.extend([Hx; 10]);
    expected.push(C);
    assert_eq!(dssp(&helix, &[0; 12]).unwrap(), expected);
}

#[test]
fn dssp_needs_a_mostly_complete_backbone() {
    assert_eq!(dssp(&alpha_helix(4), &[0; 4]), None);
    let mut sparse = alpha_helix(6);
    for r in &mut sparse[..3] {
        r.o = None;
    }
    assert!(dssp(&sparse, &[0; 6]).is_some());
    sparse[3].o = None;
    assert_eq!(dssp(&sparse, &[0; 6]), None);
}

#[test]
fn a_segment_shorter_than_four_residues_is_coil() {
    // A 12-residue helix split 9 + 3 by chain: the 3-residue tail is coil
    // and the 9-residue head is a helix of its own.
    let helix = alpha_helix(12);
    let chain = [[0; 9].as_slice(), &[1; 3]].concat();
    let ss = dssp(&helix, &chain).unwrap();
    let mut expected = vec![C];
    expected.extend([Hx; 7]);
    expected.extend([C; 4]);
    assert_eq!(ss, expected);
}

/// Ideal α-helix CAs: radius 2.3 Å, rise 1.5 Å, 100° per residue.
fn helix_cas(len: usize) -> Vec<Option<[F; 3]>> {
    (0..len)
        .map(|i| {
            let phi = (i as F) * 100.0_f64.to_radians();
            Some([2.3 * phi.cos(), 2.3 * phi.sin(), 1.5 * i as F])
        })
        .collect()
}

#[test]
fn zhang_skolnick_reads_helix_and_strand_from_ca_distances() {
    // Helix CA(i)–CA(i + 2, 3, 4) = 5.43, 5.05, 6.20 Å, within 2.1 Å of
    // 5.45, 5.18, 6.37; a window past residue 11 matches nothing.
    let mut helix = vec![Hx; 8];
    helix.extend([C; 4]);
    assert_eq!(zhang_skolnick(&helix_cas(12), &[0; 12]), helix);

    // Zig-zag strand, stride 3.37 Å, amplitude 1.76 Å: 6.74, 10.26, 13.48 Å
    // against 6.1, 10.4, 13.0 ± 1.42 Å (and 10.26 ≫ 5.18: not a helix).
    let strand: Vec<Option<[F; 3]>> = (0..8)
        .map(|i| Some([3.37 * i as F, 1.76 * (i % 2) as F, 0.0]))
        .collect();
    let mut expected = vec![St; 4];
    expected.extend([C; 4]);
    assert_eq!(zhang_skolnick(&strand, &[0; 8]), expected);
}

#[test]
fn zhang_skolnick_stops_at_a_missing_ca_and_a_chain_break() {
    let mut cas = helix_cas(12);
    cas[6] = None;
    let ss = zhang_skolnick(&cas, &[0; 12]);
    // Every window of residues 2..=6 reaches CA 6.
    assert_eq!(&ss[..2], [Hx, Hx]);
    assert!(ss[2..].iter().all(|&s| s == C));

    let chain = [[0; 6].as_slice(), &[1; 6]].concat();
    let ss = zhang_skolnick(&helix_cas(12), &chain);
    assert_eq!(ss, [Hx, Hx, C, C, C, C, Hx, Hx, C, C, C, C]);
}
