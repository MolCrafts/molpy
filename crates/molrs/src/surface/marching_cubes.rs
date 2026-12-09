//! Marching cubes: the triangles of a scalar field's level set on a voxel
//! grid.
//!
//! The grid is `shape` voxels spanning a cell whose columns may be skewed:
//! voxel `(i, j, k)` sits at `origin + (i/nx)·a + (j/ny)·b + (k/nz)·c`, so an
//! orthorhombic [`VoxelGrid`](super::VoxelGrid) passes its
//! [`cell`](super::VoxelGrid::cell) and a cube or CHGCAR file its lattice. The
//! field is stored row-major with `i` outermost, `values[(i·ny + j)·nz + k]`.
//!
//! Each cube of eight neighbouring voxels is classified by which corners lie
//! below the isovalue (Lorensen–Cline tables in Bourke's numbering); the
//! surface crosses each edge whose ends disagree, at the point where the
//! linear interpolation of the field meets the isovalue. A periodic grid also
//! meshes the cubes between the last voxel and the first, so the surface runs
//! out to the far faces of the cell.
//!
//! Every triangle carries its own three vertices and its flat face normal;
//! nothing is welded. Normals point down the field — out of the region where
//! the field is at or above the isovalue — and triangles wind
//! counter-clockwise seen from that side. Zero-area triangles, which appear
//! where a voxel sits exactly on the isovalue, are dropped.

use super::SurfaceMesh;
use crate::core::MolRsError;
use crate::op::F;

/// Cube corners as `(di, dj, dk)` offsets, in Bourke's numbering:
///
/// ```text
///   7────6
///  /|   /|
/// 4────5 |
/// | 3──|─2
/// |/   |/
/// 0────1
/// ```
const CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
];

/// Cube edges as corner pairs, each walked from its first corner.
const EDGES: [[usize; 2]; 12] = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
];

/// Field values closer than this count as equal on an edge, which is then
/// crossed at its midpoint.
const FLAT_EDGE: F = 1e-9;

/// Triangles with a face-normal length (twice the area) under this are
/// dropped.
const DEGENERATE_AREA: F = 1e-12;

/// The level set of `values` at `isovalue` as triangles.
///
/// `values` is row-major with `i` outermost, `values[(i·ny + j)·nz + k]`
/// for `shape = [nx, ny, nz]`. `cell` holds the three columns `a`, `b`, `c`
/// spanning the grid (Å; skew is fine) and `origin` the position of voxel
/// `(0, 0, 0)`, so voxel `(i, j, k)` sits at
/// `origin + (i/nx)·a + (j/ny)·b + (k/nz)·c` — a [`VoxelGrid`](super::VoxelGrid)
/// passes its [`cell`](super::VoxelGrid::cell). With `periodic`, voxel `n`
/// is voxel `0` on every axis and the cubes across the faces are meshed too,
/// with vertices on the far faces kept there (not folded back to the near
/// ones).
///
/// Every triangle owns its three vertices, each carrying the unit face
/// normal; nothing is welded. Normals point down the field — out of the
/// region at or above `isovalue` — and triangles wind counter-clockwise seen
/// from that side. Zero-area triangles are dropped.
///
/// # Errors
///
/// [`MolRsError::Validation`] when an axis has fewer than two voxels or
/// `values` does not hold one value per voxel, and when the mesh would need
/// more vertices than a `u32` index reaches.
pub fn marching_cubes(
    values: &[F],
    shape: [usize; 3],
    cell: [[F; 3]; 3],
    origin: [F; 3],
    isovalue: F,
    periodic: bool,
) -> Result<SurfaceMesh, MolRsError> {
    if shape.iter().any(|&n| n < 2) {
        return Err(MolRsError::validation(format!(
            "marching cubes needs at least 2 voxels per axis, got {shape:?}"
        )));
    }
    let voxels = shape.iter().try_fold(1usize, |acc, &n| acc.checked_mul(n));
    if voxels != Some(values.len()) {
        return Err(MolRsError::validation(format!(
            "{} values do not fill a {shape:?} grid",
            values.len()
        )));
    }
    let field = Field {
        values,
        shape,
        cell,
        origin,
        isovalue,
    };
    let cubes = if periodic {
        shape
    } else {
        shape.map(|n| n - 1)
    };
    let mut mesh = SurfaceMesh::default();
    for i in 0..cubes[0] {
        for j in 0..cubes[1] {
            for k in 0..cubes[2] {
                field.march([i, j, k], &mut mesh)?;
            }
        }
    }
    Ok(mesh)
}

/// The grid and field one call meshes.
struct Field<'a> {
    values: &'a [F],
    shape: [usize; 3],
    cell: [[F; 3]; 3],
    origin: [F; 3],
    isovalue: F,
}

impl Field<'_> {
    /// Value at voxel `ijk`, wrapped onto the grid.
    fn sample(&self, ijk: [usize; 3]) -> F {
        let [i, j, k] = std::array::from_fn(|a| ijk[a] % self.shape[a]);
        self.values[(i * self.shape[1] + j) * self.shape[2] + k]
    }

    /// World position of the fractional grid point `g` (in voxels).
    fn world(&self, g: [F; 3]) -> [F; 3] {
        let f: [F; 3] = std::array::from_fn(|a| g[a] / self.shape[a] as F);
        std::array::from_fn(|r| {
            self.origin[r]
                + f[0] * self.cell[0][r]
                + f[1] * self.cell[1][r]
                + f[2] * self.cell[2][r]
        })
    }

    /// Append the triangles of the cube whose lowest corner is `base`.
    fn march(&self, base: [usize; 3], mesh: &mut SurfaceMesh) -> Result<(), MolRsError> {
        let corner = |c: usize| -> [usize; 3] { std::array::from_fn(|a| base[a] + CORNERS[c][a]) };
        let v: [F; 8] = std::array::from_fn(|c| self.sample(corner(c)));
        let case = (0..8).fold(0usize, |acc, c| {
            acc | (usize::from(v[c] < self.isovalue) << c)
        });
        let triangles = TRI_TABLE[case];
        if triangles.is_empty() {
            return Ok(());
        }
        let mut points = [[0.0; 3]; 12];
        for (e, &[a, b]) in EDGES.iter().enumerate() {
            if (case >> a) & 1 != (case >> b) & 1 {
                let t = if (v[a] - v[b]).abs() < FLAT_EDGE {
                    0.5
                } else {
                    (self.isovalue - v[a]) / (v[b] - v[a])
                };
                let (pa, pb) = (corner(a), corner(b));
                points[e] = self.world(std::array::from_fn(|x| {
                    pa[x] as F + t * (pb[x] as F - pa[x] as F)
                }));
            }
        }
        for tri in triangles.as_chunks::<3>().0 {
            emit_flat(mesh, tri.map(|e| points[usize::from(e)]))?;
        }
        Ok(())
    }
}

/// Append one triangle with its own three vertices and unit face normal;
/// a zero-area triangle is skipped.
fn emit_flat(mesh: &mut SurfaceMesh, p: [[F; 3]; 3]) -> Result<(), MolRsError> {
    let u: [F; 3] = std::array::from_fn(|x| p[1][x] - p[0][x]);
    let w: [F; 3] = std::array::from_fn(|x| p[2][x] - p[0][x]);
    let n = [
        u[1] * w[2] - u[2] * w[1],
        u[2] * w[0] - u[0] * w[2],
        u[0] * w[1] - u[1] * w[0],
    ];
    let length = n.iter().map(|x| x * x).sum::<F>().sqrt();
    if length < DEGENERATE_AREA {
        return Ok(());
    }
    let first = u32::try_from(mesh.positions.len() + 2)
        .map_err(|_| MolRsError::validation("surface mesh passes u32::MAX vertices"))?
        - 2;
    mesh.positions.extend_from_slice(&p);
    mesh.normals
        .extend(std::iter::repeat_n(n.map(|x| x / length), 3));
    mesh.triangles.push([first, first + 1, first + 2]);
    Ok(())
}

/// Triangles per cube case, as edge triples; bit `c` of the case is set when
/// corner `c` is below the isovalue.
const TRI_TABLE: [&[u8]; 256] = [
    &[],
    &[0, 8, 3],
    &[0, 1, 9],
    &[1, 8, 3, 9, 8, 1],
    &[1, 2, 10],
    &[0, 8, 3, 1, 2, 10],
    &[9, 2, 10, 0, 2, 9],
    &[2, 8, 3, 2, 10, 8, 10, 9, 8],
    &[3, 11, 2],
    &[0, 11, 2, 8, 11, 0],
    &[1, 9, 0, 2, 3, 11],
    &[1, 11, 2, 1, 9, 11, 9, 8, 11],
    &[3, 10, 1, 11, 10, 3],
    &[0, 10, 1, 0, 8, 10, 8, 11, 10],
    &[3, 9, 0, 3, 11, 9, 11, 10, 9],
    &[9, 8, 10, 10, 8, 11],
    &[4, 7, 8],
    &[4, 3, 0, 7, 3, 4],
    &[0, 1, 9, 8, 4, 7],
    &[4, 1, 9, 4, 7, 1, 7, 3, 1],
    &[1, 2, 10, 8, 4, 7],
    &[3, 4, 7, 3, 0, 4, 1, 2, 10],
    &[9, 2, 10, 9, 0, 2, 8, 4, 7],
    &[2, 10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4],
    &[8, 4, 7, 3, 11, 2],
    &[11, 4, 7, 11, 2, 4, 2, 0, 4],
    &[9, 0, 1, 8, 4, 7, 2, 3, 11],
    &[4, 7, 11, 9, 4, 11, 9, 11, 2, 9, 2, 1],
    &[3, 10, 1, 3, 11, 10, 7, 8, 4],
    &[1, 11, 10, 1, 4, 11, 1, 0, 4, 7, 11, 4],
    &[4, 7, 8, 9, 0, 11, 9, 11, 10, 11, 0, 3],
    &[4, 7, 11, 4, 11, 9, 9, 11, 10],
    &[9, 5, 4],
    &[9, 5, 4, 0, 8, 3],
    &[0, 5, 4, 1, 5, 0],
    &[8, 5, 4, 8, 3, 5, 3, 1, 5],
    &[1, 2, 10, 9, 5, 4],
    &[3, 0, 8, 1, 2, 10, 4, 9, 5],
    &[5, 2, 10, 5, 4, 2, 4, 0, 2],
    &[2, 10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8],
    &[9, 5, 4, 2, 3, 11],
    &[0, 11, 2, 0, 8, 11, 4, 9, 5],
    &[0, 5, 4, 0, 1, 5, 2, 3, 11],
    &[2, 1, 5, 2, 5, 8, 2, 8, 11, 4, 8, 5],
    &[10, 3, 11, 10, 1, 3, 9, 5, 4],
    &[4, 9, 5, 0, 8, 1, 8, 10, 1, 8, 11, 10],
    &[5, 4, 0, 5, 0, 11, 5, 11, 10, 11, 0, 3],
    &[5, 4, 8, 5, 8, 10, 10, 8, 11],
    &[9, 7, 8, 5, 7, 9],
    &[9, 3, 0, 9, 5, 3, 5, 7, 3],
    &[0, 7, 8, 0, 1, 7, 1, 5, 7],
    &[1, 5, 3, 3, 5, 7],
    &[9, 7, 8, 9, 5, 7, 10, 1, 2],
    &[10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3],
    &[8, 0, 2, 8, 2, 5, 8, 5, 7, 10, 5, 2],
    &[2, 10, 5, 2, 5, 3, 3, 5, 7],
    &[7, 9, 5, 7, 8, 9, 3, 11, 2],
    &[9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7, 11],
    &[2, 3, 11, 0, 1, 8, 1, 7, 8, 1, 5, 7],
    &[11, 2, 1, 11, 1, 7, 7, 1, 5],
    &[9, 5, 8, 8, 5, 7, 10, 1, 3, 10, 3, 11],
    &[5, 7, 0, 5, 0, 9, 7, 11, 0, 1, 0, 10, 11, 10, 0],
    &[11, 10, 0, 11, 0, 3, 10, 5, 0, 8, 0, 7, 5, 7, 0],
    &[11, 10, 5, 7, 11, 5],
    &[10, 6, 5],
    &[0, 8, 3, 5, 10, 6],
    &[9, 0, 1, 5, 10, 6],
    &[1, 8, 3, 1, 9, 8, 5, 10, 6],
    &[1, 6, 5, 2, 6, 1],
    &[1, 6, 5, 1, 2, 6, 3, 0, 8],
    &[9, 6, 5, 9, 0, 6, 0, 2, 6],
    &[5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8],
    &[2, 3, 11, 10, 6, 5],
    &[11, 0, 8, 11, 2, 0, 10, 6, 5],
    &[0, 1, 9, 2, 3, 11, 5, 10, 6],
    &[5, 10, 6, 1, 9, 2, 9, 11, 2, 9, 8, 11],
    &[6, 3, 11, 6, 5, 3, 5, 1, 3],
    &[0, 8, 11, 0, 11, 5, 0, 5, 1, 5, 11, 6],
    &[3, 11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9],
    &[6, 5, 9, 6, 9, 11, 11, 9, 8],
    &[5, 10, 6, 4, 7, 8],
    &[4, 3, 0, 4, 7, 3, 6, 5, 10],
    &[1, 9, 0, 5, 10, 6, 8, 4, 7],
    &[10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4],
    &[6, 1, 2, 6, 5, 1, 4, 7, 8],
    &[1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7],
    &[8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6],
    &[7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9],
    &[3, 11, 2, 7, 8, 4, 10, 6, 5],
    &[5, 10, 6, 4, 7, 2, 4, 2, 0, 2, 7, 11],
    &[0, 1, 9, 4, 7, 8, 2, 3, 11, 5, 10, 6],
    &[9, 2, 1, 9, 11, 2, 9, 4, 11, 7, 11, 4, 5, 10, 6],
    &[8, 4, 7, 3, 11, 5, 3, 5, 1, 5, 11, 6],
    &[5, 1, 11, 5, 11, 6, 1, 0, 11, 7, 11, 4, 0, 4, 11],
    &[0, 5, 9, 0, 6, 5, 0, 3, 6, 11, 6, 3, 8, 4, 7],
    &[6, 5, 9, 6, 9, 11, 4, 7, 9, 7, 11, 9],
    &[10, 4, 9, 6, 4, 10],
    &[4, 10, 6, 4, 9, 10, 0, 8, 3],
    &[10, 0, 1, 10, 6, 0, 6, 4, 0],
    &[8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1, 10],
    &[1, 4, 9, 1, 2, 4, 2, 6, 4],
    &[3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4],
    &[0, 2, 4, 4, 2, 6],
    &[8, 3, 2, 8, 2, 4, 4, 2, 6],
    &[10, 4, 9, 10, 6, 4, 11, 2, 3],
    &[0, 8, 2, 2, 8, 11, 4, 9, 10, 4, 10, 6],
    &[3, 11, 2, 0, 1, 6, 0, 6, 4, 6, 1, 10],
    &[6, 4, 1, 6, 1, 10, 4, 8, 1, 2, 1, 11, 8, 11, 1],
    &[9, 6, 4, 9, 3, 6, 9, 1, 3, 11, 6, 3],
    &[8, 11, 1, 8, 1, 0, 11, 6, 1, 9, 1, 4, 6, 4, 1],
    &[3, 11, 6, 3, 6, 0, 0, 6, 4],
    &[6, 4, 8, 11, 6, 8],
    &[7, 10, 6, 7, 8, 10, 8, 9, 10],
    &[0, 7, 3, 0, 10, 7, 0, 9, 10, 6, 7, 10],
    &[10, 6, 7, 1, 10, 7, 1, 7, 8, 1, 8, 0],
    &[10, 6, 7, 10, 7, 1, 1, 7, 3],
    &[1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7],
    &[2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9],
    &[7, 8, 0, 7, 0, 6, 6, 0, 2],
    &[7, 3, 2, 6, 7, 2],
    &[2, 3, 11, 10, 6, 8, 10, 8, 9, 8, 6, 7],
    &[2, 0, 7, 2, 7, 11, 0, 9, 7, 6, 7, 10, 9, 10, 7],
    &[1, 8, 0, 1, 7, 8, 1, 10, 7, 6, 7, 10, 2, 3, 11],
    &[11, 2, 1, 11, 1, 7, 10, 6, 1, 6, 7, 1],
    &[8, 9, 6, 8, 6, 7, 9, 1, 6, 11, 6, 3, 1, 3, 6],
    &[0, 9, 1, 11, 6, 7],
    &[7, 8, 0, 7, 0, 6, 3, 11, 0, 11, 6, 0],
    &[7, 11, 6],
    &[7, 6, 11],
    &[3, 0, 8, 11, 7, 6],
    &[0, 1, 9, 11, 7, 6],
    &[8, 1, 9, 8, 3, 1, 11, 7, 6],
    &[10, 1, 2, 6, 11, 7],
    &[1, 2, 10, 3, 0, 8, 6, 11, 7],
    &[2, 9, 0, 2, 10, 9, 6, 11, 7],
    &[6, 11, 7, 2, 10, 3, 10, 8, 3, 10, 9, 8],
    &[7, 2, 3, 6, 2, 7],
    &[7, 0, 8, 7, 6, 0, 6, 2, 0],
    &[2, 7, 6, 2, 3, 7, 0, 1, 9],
    &[1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6],
    &[10, 7, 6, 10, 1, 7, 1, 3, 7],
    &[10, 7, 6, 1, 7, 10, 1, 8, 7, 1, 0, 8],
    &[0, 3, 7, 0, 7, 10, 0, 10, 9, 6, 10, 7],
    &[7, 6, 10, 7, 10, 8, 8, 10, 9],
    &[6, 8, 4, 11, 8, 6],
    &[3, 6, 11, 3, 0, 6, 0, 4, 6],
    &[8, 6, 11, 8, 4, 6, 9, 0, 1],
    &[9, 4, 6, 9, 6, 3, 9, 3, 1, 11, 3, 6],
    &[6, 8, 4, 6, 11, 8, 2, 10, 1],
    &[1, 2, 10, 3, 0, 11, 0, 6, 11, 0, 4, 6],
    &[4, 11, 8, 4, 6, 11, 0, 2, 9, 2, 10, 9],
    &[10, 9, 3, 10, 3, 2, 9, 4, 3, 11, 3, 6, 4, 6, 3],
    &[8, 2, 3, 8, 4, 2, 4, 6, 2],
    &[0, 4, 2, 4, 6, 2],
    &[1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8],
    &[1, 9, 4, 1, 4, 2, 2, 4, 6],
    &[8, 1, 3, 8, 6, 1, 8, 4, 6, 6, 10, 1],
    &[10, 1, 0, 10, 0, 6, 6, 0, 4],
    &[4, 6, 3, 4, 3, 8, 6, 10, 3, 0, 3, 9, 10, 9, 3],
    &[10, 9, 4, 6, 10, 4],
    &[4, 9, 5, 7, 6, 11],
    &[0, 8, 3, 4, 9, 5, 11, 7, 6],
    &[5, 0, 1, 5, 4, 0, 7, 6, 11],
    &[11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5],
    &[9, 5, 4, 10, 1, 2, 7, 6, 11],
    &[6, 11, 7, 1, 2, 10, 0, 8, 3, 4, 9, 5],
    &[7, 6, 11, 5, 4, 10, 4, 2, 10, 4, 0, 2],
    &[3, 4, 8, 3, 5, 4, 3, 2, 5, 10, 5, 2, 11, 7, 6],
    &[7, 2, 3, 7, 6, 2, 5, 4, 9],
    &[9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7],
    &[3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0],
    &[6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8],
    &[9, 5, 4, 10, 1, 6, 1, 7, 6, 1, 3, 7],
    &[1, 6, 10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4],
    &[4, 0, 10, 4, 10, 5, 0, 3, 10, 6, 10, 7, 3, 7, 10],
    &[7, 6, 10, 7, 10, 8, 5, 4, 10, 4, 8, 10],
    &[6, 9, 5, 6, 11, 9, 11, 8, 9],
    &[3, 6, 11, 0, 6, 3, 0, 5, 6, 0, 9, 5],
    &[0, 11, 8, 0, 5, 11, 0, 1, 5, 5, 6, 11],
    &[6, 11, 3, 6, 3, 5, 5, 3, 1],
    &[1, 2, 10, 9, 5, 11, 9, 11, 8, 11, 5, 6],
    &[0, 11, 3, 0, 6, 11, 0, 9, 6, 5, 6, 9, 1, 2, 10],
    &[11, 8, 5, 11, 5, 6, 8, 0, 5, 10, 5, 2, 0, 2, 5],
    &[6, 11, 3, 6, 3, 5, 2, 10, 3, 10, 5, 3],
    &[5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2],
    &[9, 5, 6, 9, 6, 0, 0, 6, 2],
    &[1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8],
    &[1, 5, 6, 2, 1, 6],
    &[1, 3, 6, 1, 6, 10, 3, 8, 6, 5, 6, 9, 8, 9, 6],
    &[10, 1, 0, 10, 0, 6, 9, 5, 0, 5, 6, 0],
    &[0, 3, 8, 5, 6, 10],
    &[10, 5, 6],
    &[11, 5, 10, 7, 5, 11],
    &[11, 5, 10, 11, 7, 5, 8, 3, 0],
    &[5, 11, 7, 5, 10, 11, 1, 9, 0],
    &[10, 7, 5, 10, 11, 7, 9, 8, 1, 8, 3, 1],
    &[11, 1, 2, 11, 7, 1, 7, 5, 1],
    &[0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2, 11],
    &[9, 7, 5, 9, 2, 7, 9, 0, 2, 2, 11, 7],
    &[7, 5, 2, 7, 2, 11, 5, 9, 2, 3, 2, 8, 9, 8, 2],
    &[2, 5, 10, 2, 3, 5, 3, 7, 5],
    &[8, 2, 0, 8, 5, 2, 8, 7, 5, 10, 2, 5],
    &[9, 0, 1, 5, 10, 3, 5, 3, 7, 3, 10, 2],
    &[9, 8, 2, 9, 2, 1, 8, 7, 2, 10, 2, 5, 7, 5, 2],
    &[1, 3, 5, 3, 7, 5],
    &[0, 8, 7, 0, 7, 1, 1, 7, 5],
    &[9, 0, 3, 9, 3, 5, 5, 3, 7],
    &[9, 8, 7, 5, 9, 7],
    &[5, 8, 4, 5, 10, 8, 10, 11, 8],
    &[5, 0, 4, 5, 11, 0, 5, 10, 11, 11, 3, 0],
    &[0, 1, 9, 8, 4, 10, 8, 10, 11, 10, 4, 5],
    &[10, 11, 4, 10, 4, 5, 11, 3, 4, 9, 4, 1, 3, 1, 4],
    &[2, 5, 1, 2, 8, 5, 2, 11, 8, 4, 5, 8],
    &[0, 4, 11, 0, 11, 3, 4, 5, 11, 2, 11, 1, 5, 1, 11],
    &[0, 2, 5, 0, 5, 9, 2, 11, 5, 4, 5, 8, 11, 8, 5],
    &[9, 4, 5, 2, 11, 3],
    &[2, 5, 10, 3, 5, 2, 3, 4, 5, 3, 8, 4],
    &[5, 10, 2, 5, 2, 4, 4, 2, 0],
    &[3, 10, 2, 3, 5, 10, 3, 8, 5, 4, 5, 8, 0, 1, 9],
    &[5, 10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2],
    &[8, 4, 5, 8, 5, 3, 3, 5, 1],
    &[0, 4, 5, 1, 0, 5],
    &[8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5],
    &[9, 4, 5],
    &[4, 11, 7, 4, 9, 11, 9, 10, 11],
    &[0, 8, 3, 4, 9, 7, 9, 11, 7, 9, 10, 11],
    &[1, 10, 11, 1, 11, 4, 1, 4, 0, 7, 4, 11],
    &[3, 1, 4, 3, 4, 8, 1, 10, 4, 7, 4, 11, 10, 11, 4],
    &[4, 11, 7, 9, 11, 4, 9, 2, 11, 9, 1, 2],
    &[9, 7, 4, 9, 11, 7, 9, 1, 11, 2, 11, 1, 0, 8, 3],
    &[11, 7, 4, 11, 4, 2, 2, 4, 0],
    &[11, 7, 4, 11, 4, 2, 8, 3, 4, 3, 2, 4],
    &[2, 9, 10, 2, 7, 9, 2, 3, 7, 7, 4, 9],
    &[9, 10, 7, 9, 7, 4, 10, 2, 7, 8, 7, 0, 2, 0, 7],
    &[3, 7, 10, 3, 10, 2, 7, 4, 10, 1, 10, 0, 4, 0, 10],
    &[1, 10, 2, 8, 7, 4],
    &[4, 9, 1, 4, 1, 7, 7, 1, 3],
    &[4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1],
    &[4, 0, 3, 7, 4, 3],
    &[4, 8, 7],
    &[9, 10, 8, 10, 11, 8],
    &[3, 0, 9, 3, 9, 11, 11, 9, 10],
    &[0, 1, 10, 0, 10, 8, 8, 10, 11],
    &[3, 1, 10, 11, 3, 10],
    &[1, 2, 11, 1, 11, 9, 9, 11, 8],
    &[3, 0, 9, 3, 9, 11, 1, 2, 9, 2, 11, 9],
    &[0, 2, 11, 8, 0, 11],
    &[3, 2, 11],
    &[2, 3, 8, 2, 8, 10, 10, 8, 9],
    &[9, 10, 2, 0, 9, 2],
    &[2, 3, 8, 2, 8, 10, 0, 1, 8, 1, 10, 8],
    &[1, 10, 2],
    &[1, 3, 8, 9, 1, 8],
    &[0, 9, 1],
    &[0, 3, 8],
    &[],
];

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Integer key of a position rounded to 1e-6 Å, folded into
    /// `[0, wrap)` per axis when `wrap` is given.
    fn key(p: [F; 3], wrap: Option<[F; 3]>) -> [i64; 3] {
        std::array::from_fn(|x| {
            let v = match wrap {
                Some(l) => p[x].rem_euclid(l[x]),
                None => p[x],
            };
            let k = (v * 1e6).round() as i64;
            match wrap {
                Some(l) if k == (l[x] * 1e6).round() as i64 => 0,
                _ => k,
            }
        })
    }

    /// Whether the triangles, matched by position, form a closed surface
    /// wound consistently: every directed edge appears once and its reverse
    /// once.
    pub(in crate::surface) fn closed_and_oriented(
        mesh: &SurfaceMesh,
        wrap: Option<[F; 3]>,
    ) -> bool {
        let mut edges: HashMap<([i64; 3], [i64; 3]), usize> = HashMap::new();
        for t in &mesh.triangles {
            let k = t.map(|v| key(mesh.positions[v as usize], wrap));
            for e in 0..3 {
                *edges.entry((k[e], k[(e + 1) % 3])).or_default() += 1;
            }
        }
        edges
            .iter()
            .all(|(&(a, b), &n)| n == 1 && edges.get(&(b, a)) == Some(&1))
    }

    /// Signed volume enclosed by a closed mesh, positive when it winds
    /// counter-clockwise seen from outside.
    pub(in crate::surface) fn signed_volume(mesh: &SurfaceMesh) -> F {
        mesh.triangles
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|v| mesh.positions[v as usize]);
                let cross = [
                    b[1] * c[2] - b[2] * c[1],
                    b[2] * c[0] - b[0] * c[2],
                    b[0] * c[1] - b[1] * c[0],
                ];
                (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0
            })
            .sum()
    }

    /// Unnormalised face normal of triangle `t` from its winding.
    pub(in crate::surface) fn winding_normal(mesh: &SurfaceMesh, t: usize) -> [F; 3] {
        let [a, b, c] = mesh.triangles[t].map(|v| mesh.positions[v as usize]);
        let u: [F; 3] = std::array::from_fn(|x| b[x] - a[x]);
        let w: [F; 3] = std::array::from_fn(|x| c[x] - a[x]);
        [
            u[1] * w[2] - u[2] * w[1],
            u[2] * w[0] - u[0] * w[2],
            u[0] * w[1] - u[1] * w[0],
        ]
    }

    fn dot(a: [F; 3], b: [F; 3]) -> F {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn diagonal(lengths: [F; 3]) -> [[F; 3]; 3] {
        std::array::from_fn(|a| {
            let mut column = [0.0; 3];
            column[a] = lengths[a];
            column
        })
    }

    /// Field over a grid from a function of the voxel index.
    fn fill(shape: [usize; 3], f: impl Fn(usize, usize, usize) -> F) -> Vec<F> {
        let mut values = Vec::with_capacity(shape.iter().product());
        for i in 0..shape[0] {
            for j in 0..shape[1] {
                for k in 0..shape[2] {
                    values.push(f(i, j, k));
                }
            }
        }
        values
    }

    #[test]
    fn a_single_raised_voxel_meshes_as_an_octahedron() {
        // Only the centre of a 3³ grid (unit voxels) is at or above 0.5. Each
        // of the 8 cubes has the centre as its one outside corner — the
        // complement of a one-corner case, one triangle — so 8 triangles
        // whose corners are the 6 edge midpoints at the centre ± 0.5 Å.
        let values = fill([3; 3], |i, j, k| F::from(u8::from((i, j, k) == (1, 1, 1))));
        let mesh =
            marching_cubes(&values, [3; 3], diagonal([3.0; 3]), [0.0; 3], 0.5, false).unwrap();
        assert_eq!(mesh.triangles.len(), 8);
        assert_eq!(mesh.positions.len(), 24, "every triangle owns its vertices");
        let mut distinct: Vec<[i64; 3]> = mesh.positions.iter().map(|&p| key(p, None)).collect();
        distinct.sort_unstable();
        distinct.dedup();
        let half = 500_000;
        let mid = 1_000_000;
        let mut expected = vec![
            [mid - half, mid, mid],
            [mid + half, mid, mid],
            [mid, mid - half, mid],
            [mid, mid + half, mid],
            [mid, mid, mid - half],
            [mid, mid, mid + half],
        ];
        expected.sort_unstable();
        assert_eq!(distinct, expected);
        // One face per octant, its normal (±1, ±1, ±1)/√3 pointing away from
        // the centre, i.e. down the field.
        let r3 = (1.0 as F / 3.0).sqrt();
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let centroid: [F; 3] = std::array::from_fn(|x| {
                tri.iter()
                    .map(|&v| mesh.positions[v as usize][x] - 1.0)
                    .sum::<F>()
            });
            let n = mesh.normals[tri[0] as usize];
            for x in 0..3 {
                assert!((n[x] - r3 * centroid[x].signum()).abs() < 1e-12, "{n:?}");
            }
            assert!(dot(winding_normal(&mesh, t), n) > 0.0);
        }
        // Closed, outward-wound, volume of the octahedron of radius ½:
        // (4/3)·(½)³ = 1/6.
        assert!(closed_and_oriented(&mesh, None));
        assert!((signed_volume(&mesh) - 1.0 / 6.0).abs() < 1e-12);
    }

    #[test]
    fn a_voxel_exactly_on_the_isovalue_leaves_only_dropped_degenerate_triangles() {
        // The centre equals the isovalue, so it is not inside while its
        // neighbours are; every crossing interpolates to t = 1, the centre
        // itself, and all 8 triangles collapse to a point.
        let values = fill(
            [3; 3],
            |i, j, k| if (i, j, k) == (1, 1, 1) { 0.5 } else { 0.0 },
        );
        let mesh =
            marching_cubes(&values, [3; 3], diagonal([3.0; 3]), [0.0; 3], 0.5, false).unwrap();
        assert!(mesh.is_empty() && mesh.positions.is_empty());
    }

    #[test]
    fn a_plane_field_meshes_on_the_plane_with_normals_down_the_field() {
        // value = x − 1.3 on unit voxels: the surface is x = 1.3, crossing
        // the 2 × 2 cubes of the i = 1 slab with two triangles each, and the
        // field falls towards −x.
        let shape = [4, 3, 3];
        let values = fill(shape, |i, _, _| i as F - 1.3);
        let mesh = marching_cubes(
            &values,
            shape,
            diagonal([4.0, 3.0, 3.0]),
            [0.0; 3],
            0.0,
            false,
        )
        .unwrap();
        assert_eq!(mesh.triangles.len(), 8);
        assert!(mesh.positions.iter().all(|p| (p[0] - 1.3).abs() < 1e-12));
        assert!(mesh.normals.iter().all(|n| n == &[-1.0, 0.0, 0.0]));
    }

    #[test]
    fn a_triclinic_cell_shears_the_vertices_by_the_tilt() {
        // Same field, but b = (0.6, 3, 0): grid point (i, j, k) sits at
        // (i + 0.2·j, j, k), so the plane i = 1.3 is x = 1.3 + 0.2·y, with
        // normal (−1, 0.2, 0)/√1.04 down the field.
        let shape = [4, 3, 3];
        let values = fill(shape, |i, _, _| i as F - 1.3);
        let cell = [[4.0, 0.0, 0.0], [0.6, 3.0, 0.0], [0.0, 0.0, 3.0]];
        let mesh = marching_cubes(&values, shape, cell, [1.0, 2.0, 3.0], 0.0, false).unwrap();
        assert_eq!(mesh.triangles.len(), 8);
        for p in &mesh.positions {
            let y = p[1] - 2.0;
            assert!((p[0] - 1.0 - 1.3 - 0.2 * y).abs() < 1e-12, "{p:?}");
        }
        let norm = (1.04 as F).sqrt();
        let expected = [-1.0 / norm, 0.2 / norm, 0.0];
        for n in &mesh.normals {
            assert!((0..3).all(|x| (n[x] - expected[x]).abs() < 1e-12), "{n:?}");
        }
    }

    #[test]
    fn a_sphere_field_meshes_a_closed_surface_inside_the_sphere() {
        // value = R − |p − c| on 0.5 Å voxels. R − |·| is concave, so its
        // chord along an edge crosses zero before the true root: every vertex
        // lies inside the sphere, within one voxel of it. A closed surface
        // with vertices in the ball encloses at most the ball; it stays in
        // cubes that cut the sphere, so it also encloses the ball of radius
        // R − √3·h (one cube diagonal in).
        let (radius, h) = (3.0, 0.5);
        let centre = [0.1234, 0.0567, -0.0891];
        let shape = [21; 3];
        let origin = [-5.0; 3];
        let at = |i: usize| -5.0 + i as F * h;
        let values = fill(shape, |i, j, k| {
            let d = [at(i) - centre[0], at(j) - centre[1], at(k) - centre[2]];
            radius - dot(d, d).sqrt()
        });
        let mesh =
            marching_cubes(&values, shape, diagonal([21.0 * h; 3]), origin, 0.0, false).unwrap();
        assert!(!mesh.is_empty());
        for (t, tri) in mesh.triangles.iter().enumerate() {
            let p = mesh.positions[tri[0] as usize];
            let r = [p[0] - centre[0], p[1] - centre[1], p[2] - centre[2]];
            let d = dot(r, r).sqrt();
            assert!(d <= radius + 1e-9 && d > radius - h, "{d}");
            assert!(
                dot(mesh.normals[tri[0] as usize], r) > 0.0,
                "normal points out"
            );
            assert!(dot(winding_normal(&mesh, t), r) > 0.0);
        }
        assert!(closed_and_oriented(&mesh, None));
        let ball = |r: F| 4.0 / 3.0 * std::f64::consts::PI * r.powi(3);
        let volume = signed_volume(&mesh);
        assert!(
            volume < ball(radius) && volume > ball(radius - (3.0 as F).sqrt() * h),
            "{volume}"
        );
    }

    #[test]
    fn a_periodic_slab_wraps_through_the_faces() {
        // value = 1.5 − i on a periodic 4³ grid of unit voxels: 1.5, 0.5,
        // −0.5, −1.5, then 1.5 again at i = 4. The surface crosses at
        // x = 1.5 (inside the grid) and x = 3.5 (in the wrapped cubes), 16
        // cubes × 2 triangles each; the field falls towards +x at 1.5 and −x
        // at 3.5. Folded into the cell, every edge is shared — no rim.
        let shape = [4; 3];
        let values = fill(shape, |i, _, _| 1.5 - i as F);
        let mesh = marching_cubes(&values, shape, diagonal([4.0; 3]), [0.0; 3], 0.0, true).unwrap();
        assert_eq!(mesh.triangles.len(), 64);
        for (p, n) in mesh.positions.iter().zip(&mesh.normals) {
            match p[0] {
                x if (x - 1.5).abs() < 1e-12 => assert_eq!(n, &[1.0, 0.0, 0.0]),
                x if (x - 3.5).abs() < 1e-12 => assert_eq!(n, &[-1.0, 0.0, 0.0]),
                x => panic!("vertex off the planes at x = {x}"),
            }
        }
        assert!(
            mesh.positions.iter().any(|p| p[1] == 4.0),
            "far face kept, not folded"
        );
        assert!(closed_and_oriented(&mesh, Some([4.0; 3])));
        assert!(
            !closed_and_oriented(&mesh, None),
            "unfolded, the planes have rims"
        );
        // The same field meshed free has only the x = 1.5 plane, over 3 × 3
        // cubes.
        let free =
            marching_cubes(&values, shape, diagonal([4.0; 3]), [0.0; 3], 0.0, false).unwrap();
        assert_eq!(free.triangles.len(), 18);
    }

    #[test]
    fn a_grid_that_does_not_match_its_values_is_refused() {
        let cell = diagonal([1.0; 3]);
        assert!(marching_cubes(&[0.0; 7], [2; 3], cell, [0.0; 3], 0.0, false).is_err());
        assert!(marching_cubes(&[0.0; 4], [1, 2, 2], cell, [0.0; 3], 0.0, true).is_err());
        assert!(
            marching_cubes(&[0.0; 8], [2; 3], cell, [0.0; 3], 0.0, false)
                .unwrap()
                .is_empty()
        );
    }
}
