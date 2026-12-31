"""FFI seam of the order, environment and PMFT computes.

Each class is built from its required arguments only, called once on tiny
synthetic data, and its result read back; results that feed another compute
are passed into it. The numbers themselves are tested in Rust.
"""

from __future__ import annotations

import molpy as mp
import numpy as np
import pytest
from molpy import compute as mc

BOX = 3.0


def fcc_points() -> np.ndarray:
    """A 2 x 2 x 2 FCC supercell (32 sites) filling a cube of side 3, slightly
    jittered so per-particle features vary."""
    a = BOX / 2
    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    lattice = (cells[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a
    jitter = np.random.default_rng(7).normal(scale=0.02, size=lattice.shape)
    return (lattice + jitter).astype(np.float64)


def square_points() -> np.ndarray:
    """A 3 x 3 square lattice in the z = 0 plane, spacing 1."""
    return np.array([[i, j, 0.0] for i in range(3) for j in range(3)], dtype=np.float64)


def neighbors(points: np.ndarray, cutoff: float) -> mp.core.Neighbors:
    box = mp.core.Box(mp.core.Cell.lengths([BOX] * 3))
    return mp.core.NeighborQuery(box, points, cutoff).query_self()


@pytest.fixture
def fcc() -> tuple[np.ndarray, mp.core.Neighbors]:
    points = fcc_points()
    return points, neighbors(points, 1.2)


def identity_quaternions(n: int) -> np.ndarray:
    q = np.zeros((n, 4))
    q[:, 0] = 1.0
    return q


class TestOrder:
    def test_steinhardt_result_and_qlm_round_trip(self, fcc):
        points, nb = fcc
        result = mc.Steinhardt([4, 6]).compute(neighbors=nb)
        assert isinstance(result, mc.SteinhardtResult)
        assert list(result.l) == [4, 6]
        assert result.ql.shape == (len(points), 2)
        assert result.wl is None
        assert all(isinstance(t, mc.QlmTable) for t in result.tables)
        assert result.qlm(5) is None

        table = result.qlm(6)
        assert table.order == 6
        assert table.n_particles == len(points)
        assert table.values.dtype == np.complex128
        assert np.allclose(table.ql(), result.ql[:, 1])
        assert table.norms().shape == (len(points),)
        assert table.bond_coherence(nb).ndim == 1

        solid = mc.SolidLiquid().compute(qlm=table, neighbors=nb)
        assert isinstance(solid, mc.SolidLiquidResult)
        assert solid.is_solid.shape == (len(points),)

    def test_coordination_native_periodic_faces(self):
        calc = mp.compute.ContinuousCoordination()
        for n in (1, 2):
            cells = mp.compute.RadicalVoronoi().compute(
                positions=np.array([[-0.5, 0, 0], [0.5, 0, 0]])[:n],
                simbox=mp.Box(mp.core.Cell.lengths([4.0] * 3)),
                radii=np.zeros(n),
            )
            assert cells.dimension == 3
            result = calc.compute(cells=cells)
            assert result.coord.shape == (n, 3)
            power, log, exp = result.coord.T
            assert power.shape == log.shape == exp.shape == (n,)
            if n == 1:
                np.testing.assert_allclose(result.coord, 6.0)
            else:
                np.testing.assert_allclose(result.coord[:, 0], 72 / 13)
                np.testing.assert_allclose(
                    log, 6 - np.log(0.75) / np.log(6), rtol=1e-12
                )
                np.testing.assert_allclose(exp, 4 + 2 * np.cosh(1 / 12), rtol=1e-12)
                fractions = sorted(f.pyramid_volume / 32 for f in cells.faces[0])
                np.testing.assert_allclose(fractions, [1 / 12, *([1 / 6] * 4), 1 / 4])

    @pytest.mark.parametrize("log", [False, True])
    @pytest.mark.parametrize("exp", [False, True])
    def test_coordination_import(self, log, exp):
        cells = mp.compute.VoronoiCells.from_faces(
            np.array([16.0]),
            np.array([0, 4], dtype=np.uintp),
            np.zeros(4, dtype=np.uintp),
            np.full(4, 4.0),
            np.full(4, 4.0),
            dimension=2,
        )
        assert cells.dimension == 2
        assert cells.vertices is None
        assert all(face.vector is None for face in cells.faces[0])
        with pytest.raises(ValueError, match="Voronoi cell dimension"):
            mp.compute.VoronoiVoidAnalysis().compute(
                cells=cells, is_void=[True], box_volume=64.0
            )
        for powers in ([], [0.5, -1, 0.5]):
            calc = mp.compute.ContinuousCoordination(
                powers=powers, compute_log=log, compute_exp=exp
            )
            coord = calc.compute(cells=cells).coord
            assert coord.shape == (1, len(powers) + log + exp)
            np.testing.assert_allclose(coord, 4.0)

    def test_coordination_invalid_geometry(self):
        with pytest.raises(ValueError, match="powers"):
            mp.compute.ContinuousCoordination(powers=[np.inf])
        args = dict(
            volumes=np.ones(2),
            offsets=np.array([0, 1, 2], dtype=np.uintp),
            neighbors=np.array([1, 0], dtype=np.uintp),
            weights=np.ones(2),
            distances=np.ones(2),
            dimension=3,
        )
        with pytest.raises(ValueError, match="faces"):
            mp.compute.ContinuousCoordination().compute(
                cells=mp.compute.VoronoiCells.from_faces(**args)
            )
        for bad in (
            dict(dimension=4),
            dict(offsets=np.array([0, 3, 2], dtype=np.uintp)),
            dict(offsets=np.array([1, 1, 2], dtype=np.uintp)),
            dict(offsets=np.array([0, 1, 1], dtype=np.uintp)),
            dict(neighbors=np.array([2, 0], dtype=np.uintp)),
            dict(volumes=np.zeros(2)),
            dict(weights=np.ones(1)),
            dict(weights=np.array([np.nan, 1.0])),
            dict(distances=np.zeros(2)),
        ):
            with pytest.raises(ValueError):
                mp.compute.VoronoiCells.from_faces(**(args | bad))

    def test_steinhardt_wl_setting(self, fcc):
        _, nb = fcc
        result = mc.Steinhardt([6], wl=True).compute(neighbors=nb)
        assert result.wl.shape == result.ql.shape

    def test_hexatic(self):
        points = square_points()
        result = mc.Hexatic(4).compute(neighbors=neighbors(points, 1.1))
        assert result.k == 4
        assert result.psi.dtype == np.complex128
        assert result.psi.shape == (len(points),)

    def test_weighted_bond_order(self):
        nb = mp.core.Neighbors(
            True, 3, 3, [0, 0], [1, 2], disp=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        )
        weights = np.array([3.0, 0.0, 1.0])[::2]
        order = mp.compute.Steinhardt([4, 6], average=True, wl=True)
        result = order.compute(neighbors=nb, weights=weights)
        assert result.wl.shape == result.ql.shape == (3, 2)
        assert result.ql[0, 0] ** 2 == pytest.approx((74 + 70 * 3 / 8) / 144)
        hexatic = mp.compute.Hexatic(6)
        psi = hexatic.compute(neighbors=nb, weights=weights).psi
        np.testing.assert_allclose(psi, [0.5, 1, -1], atol=1e-14, rtol=0)
        for calc in (order, hexatic):
            for invalid in ([1.0], [1.0, -1.0], [np.nan, 1.0], [0.0, 1.0]):
                with pytest.raises(ValueError, match="weights"):
                    calc.compute(neighbors=nb, weights=np.array(invalid))
            with pytest.raises(TypeError, match="1-D float64"):
                calc.compute(neighbors=nb, weights=weights[:, None])

    def test_directed_bond_order(self):
        nb = mp.core.Neighbors(
            False,
            4,
            4,
            [0, 1],
            [1, 2],
            dist_sq=[1.0, 1.0],
            disp=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        psi = mp.compute.Hexatic(6).compute(neighbors=nb).psi
        np.testing.assert_allclose(psi[:2], [1, -1], atol=1e-14, rtol=0)
        assert np.isnan(psi[2:].real).all() and np.isnan(psi[2:].imag).all()
        for average in (False, True):
            count = 1 if average else 2
            for normalize in (False, True):
                calc = mp.compute.Steinhardt(
                    [4], average=average, wl=True, wl_normalize=normalize
                )
                result = calc.compute(neighbors=nb)
                for values in (result.ql, result.wl, result.qlm(4).values):
                    assert np.isfinite(values[:count]).all()
                    assert np.isnan(values[count:]).all()
                assert result.ql[0, 0] ** 2 == pytest.approx(11 / 16 if average else 1)

    def test_bond_order_requires_one_population(self):
        nb = mp.core.Neighbors(False, 2, 1, [0], [1], disp=[[1.0, 0.0, 0.0]])
        for calc in (mp.compute.Hexatic(6), mp.compute.Steinhardt([4])):
            with pytest.raises(ValueError):
                calc.compute(neighbors=nb)

    def test_nematic_aligned(self):
        directors = np.tile([0.0, 0.0, 1.0], (5, 1))
        result = mc.Nematic().compute(directors=directors)
        assert result.order == pytest.approx(1.0)
        assert result.q_tensor.shape == (3, 3)
        assert result.director.shape == (3,)

    def test_cubatic(self):
        angle = np.pi / 12
        frames = np.array([[1.0, 0, 0, 0], [np.cos(angle), 0, 0, np.sin(angle)]])
        result = mp.compute.Cubatic(seed=7).compute(orientations=frames)
        assert result.order == pytest.approx(43 / 48, rel=1e-12)
        assert result.orientation.shape == (4,)
        assert result.director_basis.shape == (3, 3)
        assert result.global_tensor.shape == result.cubatic_tensor.shape == (3,) * 4
        assert result.global_tensor[0, 0, 0, 0] == pytest.approx(17 / 40)
        np.testing.assert_allclose(result.particle_order, [11 / 16] * 2, rtol=1e-12)

    def test_cubatic_invalid_frames(self):
        calc = mp.compute.Cubatic()
        for frames in (
            np.empty((0, 4)),
            np.ones((1, 3)),
            np.zeros((1, 4)),
            np.full((1, 4), np.inf),
        ):
            with pytest.raises(ValueError):
                calc.compute(orientations=frames)

    def test_core_errors_are_value_errors(self):
        with pytest.raises(ValueError):
            mc.Steinhardt([])
        with pytest.raises(ValueError):
            mc.Nematic().compute(directors=np.zeros((0, 3)))


class TestEnvironment:
    def test_bond_orientational_order(self, fcc):
        _, nb = fcc
        result = mc.BondOrientationalOrder(4, 8).compute(neighbors=nb)
        assert result.bond_order.shape == (4, 8)
        assert result.raw_counts.shape == (4, 8)
        assert len(result.theta_edges) == 5
        np.testing.assert_allclose(result.theta_edges, np.linspace(0, np.pi, 5))
        np.testing.assert_allclose(result.phi_edges, np.linspace(-np.pi, np.pi, 9))
        assert result.raw_counts.sum() == 2 * nb.n_pairs
        area = np.outer(-np.diff(np.cos(result.theta_edges)), np.diff(result.phi_edges))
        np.testing.assert_allclose(
            result.bond_order * area, result.raw_counts, rtol=1e-12
        )

    def test_local_descriptors_feature_matrix(self, fcc):
        _, nb = fcc
        result = mc.LocalDescriptors(2).compute(neighbors=nb)
        assert result.l_max == 2
        assert result.features.shape[1] == 2 * result.n_sphs
        z = result.descriptor(0, 0, 0)
        assert isinstance(z, complex)
        assert result.descriptor(0, 3, 0) is None
        features = result.features
        assert np.shares_memory(features, result.features)
        del result
        assert features[0, 0] == z.real
        with pytest.raises(ValueError):
            features.setflags(write=True)
        with pytest.raises(ValueError):
            features[0, 0] = 0.0

    def test_descriptor_frames(self):
        nb = mp.core.Neighbors(
            False,
            2,
            3,
            [1, 0, 1],
            [0, 1, 1],
            disp=[[2.0, 0.0, 0.0], [0.0] * 3, [0.0, 1.0, 0.0]],
        )
        q = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]])
        calc = mp.compute.LocalDescriptors(
            1, mode="particle_local", max_num_neighbors=1
        )
        result = calc.compute(neighbors=nb, orientations=q)
        assert result.descriptor(0, 1, 1) == pytest.approx(
            1j * np.sqrt(3 / (8 * np.pi))
        )
        assert result.descriptor(1, 1, 0) == pytest.approx(-np.sqrt(3 / (4 * np.pi)))
        np.testing.assert_array_equal(result.features[2], np.zeros(8))
        np.testing.assert_array_equal(
            result.features, calc.compute(neighbors=nb, orientations=-q).features
        )
        local = mp.compute.LocalDescriptors(0, mode="neighborhood").compute(
            neighbors=nb
        )
        np.testing.assert_allclose(local.features[:, 0], 1 / np.sqrt(4 * np.pi))
        for invalid in (None, q[:2], q[:, :3], q * 0, np.full_like(q, np.nan)):
            with pytest.raises(ValueError):
                calc.compute(neighbors=nb, orientations=invalid)
        with pytest.raises(ValueError):
            mp.compute.LocalDescriptors(1).compute(neighbors=nb, orientations=q)
        with pytest.raises(ValueError):
            mp.compute.LocalDescriptors(1, mode="unknown")

    def test_descriptor_neighborhood_pole(self):
        # The second bond is orthogonal to the other three and has the
        # largest inertia eigenvalue (43). Only zonal harmonics survive.
        nb = mp.core.Neighbors(
            False,
            4,
            1,
            [0] * 4,
            [0, 1, 2, 3],
            disp=[[1, 2, 1], [-1, 0, 1], [-3, 1, -3], [-1, -4, -1]],
        )
        result = mp.compute.LocalDescriptors(6, mode="neighborhood").compute(
            neighbors=nb
        )
        expected = np.zeros(49, dtype=complex)
        for degree in range(7):
            expected[degree * (degree + 1)] = (-1) ** degree * np.sqrt(
                (2 * degree + 1) / (4 * np.pi)
            )
        np.testing.assert_allclose(
            result.features[1].view(complex), expected, atol=1e-14, rtol=0
        )

    def test_descriptor_invalid_bonds(self):
        for i, j, x in ((1, 0, 1.0), (0, 1, 1.0), (0, 0, np.inf)):
            nb = mp.core.Neighbors(False, 1, 1, [i], [j], disp=[[x, 0.0, 0.0]])
            with pytest.raises(ValueError):
                mp.compute.LocalDescriptors(1).compute(neighbors=nb)

    def test_local_bond_projection(self, fcc):
        points, nb = fcc
        out = mc.LocalBondProjection().compute(
            neighbors=nb,
            proj_vectors=np.array([[0.0, 0.0, 1.0]]),
            orientations=identity_quaternions(len(points)),
        )
        assert out.projections.shape[1] == 1

    def test_local_bond_projection_point_frame(self):
        neighbors = mp.core.Neighbors(
            False, 2, 1, [0, 0], [1, 0], disp=[[2.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        )
        axes = np.array([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        orientations = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        analyzer = mp.compute.LocalBondProjection()
        out = analyzer.compute(
            neighbors=neighbors, proj_vectors=axes, orientations=orientations
        )
        np.testing.assert_array_equal(out.projections, [[-6, 0], [0, 0]])
        np.testing.assert_array_equal(
            out.normed_projections, [[-3, 0], [np.nan, np.nan]]
        )
        with pytest.raises(ValueError, match="one per point"):
            analyzer.compute(
                neighbors=neighbors, proj_vectors=axes, orientations=orientations[:1]
            )

    def test_local_bond_projection_invalid_point(self):
        neighbors = mp.core.Neighbors(False, 1, 1, [0], [1], disp=[[1.0, 0.0, 0.0]])
        with pytest.raises(ValueError, match="point index"):
            mp.compute.LocalBondProjection().compute(
                neighbors=neighbors,
                proj_vectors=np.eye(3),
                orientations=identity_quaternions(1),
            )

    def test_environment_match(self, fcc):
        points, nb = fcc
        result = mc.EnvironmentMatch(0.1).compute(neighbors=nb)
        assert isinstance(result, mc.EnvironmentMatchResult)
        assert len(result.cluster_idx) == len(points)
        assert result.n_clusters >= 1

    def test_environment_vector_threshold(self):
        a = np.diag([1.0, 1.5, 2.0])
        rotated = a[[2, 0, 1]] @ np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        stretched = rotated.copy()
        stretched[0, 2] += 0.125
        nb = mp.core.Neighbors(
            False,
            12,
            3,
            [0] * 3 + [1] * 3 + [2] * 3,
            list(range(3, 12)),
            disp=np.vstack([a, rotated, stretched]).tolist(),
        )
        fixed = mp.compute.EnvironmentMatch(threshold=0.125)
        aligned = mp.compute.EnvironmentMatch(threshold=0.125, registration=True)
        np.testing.assert_array_equal(
            fixed.compute(neighbors=nb).cluster_idx, [0, 1, 2]
        )
        np.testing.assert_array_equal(
            aligned.compute(neighbors=nb).cluster_idx, [0, 0, 1]
        )
        limited = mp.compute.EnvironmentMatch(
            0.125, registration=True, max_neighbors_for_registration=2
        )
        with pytest.raises(ValueError, match="registration limit"):
            limited.compute(neighbors=nb)

    def test_angular_separation_global(self):
        out = mc.AngularSeparationGlobal().compute(
            query=identity_quaternions(3), reference=identity_quaternions(2)
        )
        assert out.angles.shape == (3, 2)
        assert np.allclose(out.angles, 0.0)

    def test_angular_separation_neighbor(self, fcc):
        points, nb = fcc
        q = identity_quaternions(len(points))
        out = mc.AngularSeparationNeighbor().compute(
            neighbors=nb, query_orientations=q, point_orientations=q
        )
        assert np.allclose(out.angles, 0.0)


class TestPmft:
    def test_cross_orientations(self):
        box = mp.core.Box(mp.core.Cell.lengths([10.0] * 3))
        points = np.array([[1.0, 0, 0], [5.0, 5, 0], [7.0, 7, 0]])
        pairs = mp.core.NeighborQuery(box, points, 1.5).query(np.zeros((1, 3)))
        query = np.array([np.pi / 2])
        angles = np.array([0.0, 1.0, 2.0])
        xy = mp.compute.PmftXy(2, 2, 4, 4)
        rotated = xy.compute(pairs=pairs, query_orientations=query)
        assert rotated.raw_counts[2, 1] == 1
        assert xy.compute(pairs=pairs).raw_counts[3, 2] == 1
        with pytest.raises(ValueError):
            xy.compute(pairs=pairs, orientations=angles, query_orientations=query)
        xyz = mp.compute.PmftXyz(2, 2, 2, 4, 4, 4)
        quat = np.array([[0.0, 0, 0, 1]])
        assert (
            xyz.compute(pairs=pairs, query_orientations=quat).raw_counts[1, 2, 2] == 1
        )
        with pytest.raises(ValueError):
            xyz.compute(pairs=pairs, query_orientations=np.zeros((1, 4)))
        xyt = mp.compute.PmftXyt(2, 2, 4, 4, 4)
        r12 = mp.compute.PmftR12(2, 2, 4, 4)
        for estimator, cell in [(xyt, (2, 1, 2)), (r12, (1, 0, 3))]:
            result = estimator.compute(
                pairs=pairs, orientations=angles, query_orientations=query
            )
            assert result.raw_counts[cell] == result.raw_counts.sum() == 1
            with pytest.raises(TypeError, match="orientations"):
                estimator.compute(pairs=pairs, query_orientations=query)
            with pytest.raises(ValueError, match="orientations for"):
                estimator.compute(
                    pairs=pairs, orientations=None, query_orientations=query
                )
            with pytest.raises(ValueError):
                estimator.compute(pairs=pairs, orientations=angles)
            with pytest.raises(ValueError):
                estimator.compute(
                    pairs=pairs, orientations=query, query_orientations=query
                )

    def test_equal_cross_populations_can_have_distinct_angles(self):
        box = mp.core.Box(mp.core.Cell.lengths([10.0] * 3))
        points = np.array([[1.0, 0, 0]])
        pairs = mp.core.NeighborQuery(box, points, 1.5).query(np.zeros((1, 3)))
        r12 = mp.compute.PmftR12(2, 2, 4, 4)
        shared = r12.compute(pairs=pairs, orientations=np.zeros(1))
        separate = r12.compute(
            pairs=pairs,
            orientations=np.zeros(1),
            query_orientations=np.array([np.pi / 2]),
        )
        assert shared.raw_counts[1, 0, 2] == separate.raw_counts[1, 0, 3] == 1

    @pytest.mark.parametrize(
        ("cls", "args"),
        [
            (mc.PmftR12, (1.2, 4, 3, 3)),
            (mc.PmftXy, (1.2, 1.2, 4, 4)),
            (mc.PmftXyt, (1.2, 1.2, 4, 4, 3)),
        ],
    )
    def test_planar(self, cls, args):
        points = square_points()
        nb = neighbors(points, 1.1)
        result = cls(*args).compute(pairs=nb, orientations=np.zeros(len(points)))
        assert isinstance(result, mc.PmftResult)
        assert result.density.shape == result.pmf.shape == result.raw_counts.shape
        assert len(result.edges) == result.density.ndim
        assert result.raw_counts.sum() > 0

    def test_xyz(self, fcc):
        points, nb = fcc
        result = mc.PmftXyz(1.2, 1.2, 1.2, 4, 4, 4).compute(
            pairs=nb, orientations=identity_quaternions(len(points))
        )
        assert result.density.shape == (4, 4, 4)


class TestFeatureRoundTrip:
    def test_steinhardt_result_feeds_pca(self, fcc):
        points, nb = fcc
        steinhardt = mp.compute.Steinhardt([4, 6]).compute(neighbors=nb)
        fit = mp.compute.Pca(1).compute(features=steinhardt)
        assert fit.coords.shape == (len(points), 1)
        np.testing.assert_allclose(fit.transform(features=steinhardt), fit.coords)

    def test_local_descriptors_result_feeds_kmeans(self, fcc):
        # Pca would refuse it: the l = 0 columns are constant.
        kmeans = getattr(mc, "Kmeans", None)
        if kmeans is None:
            pytest.skip("Kmeans is not bound in this build")
        _, nb = fcc
        descriptors = mc.LocalDescriptors(2).compute(neighbors=nb)
        labels = kmeans(2).compute(features=descriptors).labels
        assert len(labels) == descriptors.features.shape[0]
