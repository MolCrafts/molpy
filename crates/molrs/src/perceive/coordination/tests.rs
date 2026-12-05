use super::*;
use crate::core::Cell;
use ndarray::Array2;

const ZR_O: PairWindow = PairWindow {
    a: Element::Zr,
    b: Element::O,
    min: 0.0,
    max: 2.4,
};

fn atoms(rows: &[(Element, [F; 3])]) -> (Array2<F>, Vec<Option<Element>>) {
    let positions = Array2::from_shape_fn((rows.len(), 3), |(i, k)| rows[i].1[k]);
    (positions, rows.iter().map(|r| Some(r.0)).collect())
}

fn cubic(a: F) -> SimBox {
    SimBox::new(Cell::Lengths([a; 3]), [0.0; 3], [true; 3]).unwrap()
}

fn run(
    rows: &[(Element, [F; 3])],
    cell: Option<&SimBox>,
    windows: &[PairWindow],
    centre_rows: usize,
) -> Vec<Polyhedron> {
    let (positions, species) = atoms(rows);
    coordination_polyhedra(positions.view(), &species, cell, windows, centre_rows).unwrap()
}

fn has(vertices: &[[F; 3]], p: [F; 3]) -> bool {
    vertices.iter().any(|v| norm(sub(*v, p)) < 1e-9)
}

fn edge_lengths(p: &Polyhedron) -> Vec<F> {
    p.edges
        .iter()
        .map(|e| norm(sub(p.vertices[e[0] as usize], p.vertices[e[1] as usize])))
        .collect()
}

/// A Zr on the corner of a 10 Å cubic cell with its six O at ±2 Å along
/// the axes: three next to it, three across the cell at 8 Å.
fn corner_octahedron() -> Vec<(Element, [F; 3])> {
    vec![
        (Element::Zr, [0.0, 0.0, 0.0]),
        (Element::O, [2.0, 0.0, 0.0]),
        (Element::O, [8.0, 0.0, 0.0]),
        (Element::O, [0.0, 2.0, 0.0]),
        (Element::O, [0.0, 8.0, 0.0]),
        (Element::O, [0.0, 0.0, 2.0]),
        (Element::O, [0.0, 0.0, 8.0]),
    ]
}

/// Cubic SrTiO₃, one formula unit, a = 3.9 Å: Sr corner, Ti centre, O faces.
fn perovskite() -> Vec<(Element, [F; 3])> {
    let h = 1.95;
    vec![
        (Element::Sr, [0.0, 0.0, 0.0]),
        (Element::Ti, [h, h, h]),
        (Element::O, [h, h, 0.0]),
        (Element::O, [h, 0.0, h]),
        (Element::O, [0.0, h, h]),
    ]
}

fn axis_points(centre: [F; 3], d: F) -> Vec<[F; 3]> {
    (0..3)
        .flat_map(|k| {
            [d, -d].map(|s| {
                let mut p = centre;
                p[k] += s;
                p
            })
        })
        .collect()
}

#[test]
fn an_octahedron_has_eight_faces_and_twelve_edges() {
    let p = Polyhedron::from_vertices(0, axis_points([0.0; 3], 2.0))
        .unwrap()
        .unwrap();
    assert_eq!((p.triangles.len(), p.edges.len()), (8, 12));
    // Every edge joins neighbouring vertices (2√2 Å), never opposite ones.
    for len in edge_lengths(&p) {
        assert!((len - 8.0_f64.sqrt()).abs() < 1e-12);
    }
}

#[test]
fn a_cube_is_outlined_without_its_face_diagonals() {
    let mut corners = Vec::new();
    for x in [-1.0, 1.0] {
        for y in [-1.0, 1.0] {
            for z in [-1.0, 1.0] {
                corners.push([x, y, z]);
            }
        }
    }
    let cube = Polyhedron::from_vertices(0, corners).unwrap().unwrap();
    assert_eq!((cube.triangles.len(), cube.edges.len()), (12, 12));
    for len in edge_lengths(&cube) {
        assert!((len - 2.0).abs() < 1e-12);
    }
}

#[test]
fn a_square_planar_site_is_a_two_triangle_fan() {
    let square = vec![
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [-2.0, 0.0, 0.0],
        [0.0, -2.0, 0.0],
    ];
    let p = Polyhedron::from_vertices(7, square).unwrap().unwrap();
    assert_eq!((p.center, p.triangles.len(), p.edges.len()), (7, 2, 4));
    for len in edge_lengths(&p) {
        assert!((len - 8.0_f64.sqrt()).abs() < 1e-12);
    }
    // The two triangles tile the square (side 2√2, area 8).
    let area: F = p
        .triangles
        .iter()
        .map(|t| {
            let [a, b, c] = t.map(|k| p.vertices[k as usize]);
            0.5 * norm(cross(sub(b, a), sub(c, a)))
        })
        .sum();
    assert!((area - 8.0).abs() < 1e-12);
}

#[test]
fn three_ligands_are_one_face_with_three_edges() {
    let p = Polyhedron::from_vertices(0, vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        .unwrap()
        .unwrap();
    assert_eq!(p.triangles.len(), 1);
    let mut face = p.triangles[0];
    face.sort_unstable();
    assert_eq!(face, [0, 1, 2]);
    let mut edges = p.edges.clone();
    edges.sort_unstable();
    assert_eq!(edges, [[0, 1], [0, 2], [1, 2]]);
}

#[test]
fn collinear_or_fewer_than_three_ligands_make_none() {
    let two = vec![[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]];
    assert_eq!(Polyhedron::from_vertices(0, two).unwrap(), None);
    let line = vec![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
    assert_eq!(Polyhedron::from_vertices(0, line).unwrap(), None);
    let longer = vec![[0.0; 3], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]];
    assert_eq!(Polyhedron::from_vertices(0, longer).unwrap(), None);
}

#[test]
fn a_non_finite_vertex_is_refused() {
    let vertices = vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, F::NAN, 0.0]];
    assert!(Polyhedron::from_vertices(0, vertices).is_err());
}

#[test]
fn a_centre_on_the_cell_corner_keeps_a_whole_octahedron() {
    let polyhedra = run(&corner_octahedron(), Some(&cubic(10.0)), &[ZR_O], 7);
    assert_eq!(polyhedra.len(), 1);
    let p = &polyhedra[0];
    assert_eq!(p.center, 0);
    assert_eq!(
        (p.vertices.len(), p.triangles.len(), p.edges.len()),
        (6, 8, 12)
    );
    // The O across the cell come back around the centre: ±2 Å, not 8 Å.
    for v in axis_points([0.0; 3], 2.0) {
        assert!(has(&p.vertices, v), "missing vertex {v:?}");
    }
}

#[test]
fn no_ligands_are_taken_across_a_missing_cell() {
    let polyhedra = run(&corner_octahedron(), None, &[ZR_O], 7);
    assert_eq!(polyhedra.len(), 1);
    let p = &polyhedra[0];
    assert_eq!(
        (p.vertices.len(), p.triangles.len(), p.edges.len()),
        (3, 1, 3)
    );
    for v in [[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]] {
        assert!(has(&p.vertices, v));
    }
}

#[test]
fn windows_are_directed_and_bounded() {
    let cell = cubic(10.0);
    // O as centre with Zr ligands: each O has one Zr, too few for a face.
    let o_zr = PairWindow {
        a: Element::O,
        b: Element::Zr,
        ..ZR_O
    };
    assert!(run(&corner_octahedron(), Some(&cell), &[o_zr], 7).is_empty());
    // Every Zr–O is 2 Å: a window from 2.1 Å takes none.
    let far = PairWindow { min: 2.1, ..ZR_O };
    assert!(run(&corner_octahedron(), Some(&cell), &[far], 7).is_empty());
    // The window's bounds are inclusive.
    let exact = PairWindow {
        min: 2.0,
        max: 2.0,
        ..ZR_O
    };
    assert_eq!(run(&corner_octahedron(), Some(&cell), &[exact], 7).len(), 1);
}

#[test]
fn a_thin_cell_makes_every_image_within_the_window_a_vertex() {
    let ti_o = PairWindow {
        a: Element::Ti,
        b: Element::O,
        min: 0.0,
        max: 2.3,
    };
    let polyhedra = run(&perovskite(), Some(&cubic(3.9)), &[ti_o], 5);
    assert_eq!(polyhedra.len(), 1);
    let p = &polyhedra[0];
    assert_eq!(p.center, 1);
    // Each O sits 1.95 Å from the Ti through two images: six vertices.
    assert_eq!(
        (p.vertices.len(), p.triangles.len(), p.edges.len()),
        (6, 8, 12)
    );
    for v in axis_points([1.95; 3], 1.95) {
        assert!(has(&p.vertices, v), "missing vertex {v:?}");
    }
}

#[test]
fn an_atom_takes_its_own_images_as_ligands() {
    let sr_sr = PairWindow {
        a: Element::Sr,
        b: Element::Sr,
        min: 0.0,
        max: 4.0,
    };
    let polyhedra = run(&perovskite(), Some(&cubic(3.9)), &[sr_sr], 5);
    assert_eq!(polyhedra.len(), 1);
    let p = &polyhedra[0];
    assert_eq!(p.center, 0);
    assert_eq!(p.vertices.len(), 6);
    for v in axis_points([0.0; 3], 3.9) {
        assert!(has(&p.vertices, v), "missing vertex {v:?}");
    }
}

#[test]
fn rows_past_centre_rows_are_ligands_but_never_centres() {
    // Row 4 is a Si with three Si partners (rows 1, 2 and 5).
    let si = |p: [F; 3]| (Element::Si, p);
    let rows = [
        si([0.0, 0.0, 0.0]),
        si([2.0, 0.0, 0.0]),
        si([0.0, 2.0, 0.0]),
        si([0.0, 0.0, 2.0]),
        si([2.0, 2.0, 0.0]),
        si([2.0, 2.0, 2.0]),
    ];
    let si_si = PairWindow {
        a: Element::Si,
        b: Element::Si,
        min: 0.0,
        max: 2.1,
    };
    let centres = |n: usize| -> Vec<usize> {
        run(&rows, None, &[si_si], n)
            .iter()
            .map(|p| p.center)
            .collect()
    };
    assert_eq!(centres(6), [0, 4]);
    assert_eq!(centres(100), [0, 4]);
    assert_eq!(centres(4), [0]);
    // Row 3 is past `centre_rows` yet still a vertex of row 0's polyhedron.
    let only = run(&rows, None, &[si_si], 3);
    assert_eq!(only.len(), 1);
    assert!(has(&only[0].vertices, [0.0, 0.0, 2.0]));
    assert!(run(&rows, None, &[si_si], 0).is_empty());
}

#[test]
fn an_unknown_species_matches_no_window() {
    let (positions, mut species) = atoms(&corner_octahedron());
    species[1] = None;
    let polyhedra =
        coordination_polyhedra(positions.view(), &species, Some(&cubic(10.0)), &[ZR_O], 7).unwrap();
    assert_eq!(polyhedra[0].vertices.len(), 5);
    assert!(!has(&polyhedra[0].vertices, [2.0, 0.0, 0.0]));
}

#[test]
fn nothing_is_found_without_windows_or_partners() {
    assert!(run(&corner_octahedron(), None, &[], 7).is_empty());
    assert!(run(&corner_octahedron()[..1], None, &[ZR_O], 1).is_empty());
}

#[test]
fn malformed_inputs_are_refused() {
    let (positions, species) = atoms(&corner_octahedron());
    let call = |positions: Fnx3View<'_>, species: &[Option<Element>], windows: &[PairWindow]| {
        coordination_polyhedra(positions, species, None, windows, 7)
    };
    assert!(call(positions.view(), &species[..6], &[ZR_O]).is_err());
    let inverted = PairWindow {
        min: 3.0,
        max: 2.0,
        ..ZR_O
    };
    assert!(call(positions.view(), &species, &[inverted]).is_err());
    let empty = PairWindow { max: 0.0, ..ZR_O };
    assert!(call(positions.view(), &species, &[empty]).is_err());
    let mut bad = positions.clone();
    bad[[2, 1]] = F::INFINITY;
    assert!(call(bad.view(), &species, &[ZR_O]).is_err());
    let flat = Array2::<F>::zeros((7, 2));
    assert!(call(flat.view(), &species, &[ZR_O]).is_err());
}
