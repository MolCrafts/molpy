"""FFI seam of the binned, gridded and pair-dynamics computes.

Each class is built from its required arguments only and called once on tiny
synthetic data; the assertions check that data crosses the boundary and the
result comes back with the right types and shapes. Numerical correctness is
pinned by the Rust tests in ``molrs::compute``.
"""

from __future__ import annotations

import molpy as mp
import molpy.compute as mc
import numpy as np
import pytest

L = 6.0


@pytest.fixture
def box():
    return mp.core.Box(mp.core.Cell.lengths([L] * 3))


@pytest.fixture
def points():
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.0, L, size=(20, 3))
    pts[1] = pts[0] + [0.8, 0.0, 0.0]  # one pair certainly bound
    return pts


@pytest.fixture
def table(box, points):
    return mp.core.NeighborQuery(box, points, 2.5).query_self()


class TestRdf:
    def test_coincident_distinct_particles(self, box):
        points = np.array([[0.0, 0, 0], [0, 0, 0], [1.25, 0, 0]])
        search = mp.core.NeighborList(2.0)
        search.build(points, box)
        cross = mp.core.NeighborQuery(box, points[1:], 2.0).query(points[:1])
        rdf = mp.compute.Rdf(4, 2.0, 0.0)
        self_counts = [1, 0, 2, 0]
        self_coordination = [2 / 3, 2 / 3, 2, 2]
        for source, counts, coordination in (
            (search, self_counts, self_coordination),
            (search.neighbors(), self_counts, self_coordination),
            (cross, [1, 0, 1, 0], [1, 1, 2, 2]),
        ):
            acc = rdf.accumulator()
            acc.push(source)
            result = acc.finish()
            np.testing.assert_array_equal(result.n_r, counts)
            np.testing.assert_array_equal(result.coordination(), coordination)

    def test_folds_one_pair_source_per_frame_of_either_kind(self, box, points, table):
        engine = mp.core.NeighborList(2.5)
        engine.build(points, box)
        acc = mc.Rdf(10, 2.5, 0.0).accumulator()
        assert isinstance(acc, mc.RdfAccumulator)
        acc.push(table)
        acc.push(engine)
        assert acc.n_frames == 2
        out = acc.finish()
        assert isinstance(out, mc.RdfResult)
        assert out.rdf.shape == (10,)
        assert out.bin_edges.shape == (11,)
        assert out.n_frames == 2

    def test_finish_does_not_consume_the_accumulator(self, table):
        acc = mc.Rdf(10, 2.5, 0.0).accumulator()
        acc.push(table)
        first = acc.finish()
        acc.push(table)
        assert (first.n_frames, acc.finish().n_frames) == (1, 2)
        np.testing.assert_allclose(acc.finish().rdf, first.rdf)

    def test_rejects_a_non_pair_source(self):
        with pytest.raises(TypeError, match="pair source"):
            mc.Rdf(10, 2.5, 0.0).accumulator().push(np.zeros((2, 3)))

    def test_is_a_stream_without_a_batch_compute(self):
        assert isinstance(mc.Rdf(10, 2.5, 0.0), mc.Stream)
        assert not hasattr(mc.Rdf, "compute")


class TestDensity:
    def test_correlation_function(self, points, table):
        n = len(points)
        out = mc.CorrelationFunction(5, 2.5, 0.0).compute(
            pairs=table, values_a=np.ones(n), values_b=np.ones(n)
        )
        assert isinstance(out, mc.CorrelationFunctionResult)
        assert out.correlation.shape == (5,)
        assert out.bin_counts.dtype == np.uint64

    def test_correlation_at_zero_distance(self, box):
        points = np.array([[0.0, 0, 0], [0, 0, 0], [1.25, 0, 0]])
        search = mp.core.NeighborList(2.0)
        search.build(points, box)
        cf = mp.compute.CorrelationFunction(4, 2.0, 0.0)
        for source in (search, search.neighbors(disp=False)):
            out = cf.compute(
                pairs=source,
                values_a=np.array([2.0, 1.0, 4.0]),
                values_b=np.array([4.0, 4.0, 5.0]),
            )
            np.testing.assert_array_equal(out.bin_counts, [2, 0, 4, 0])
            np.testing.assert_array_equal(out.correlation, [6, 0, 11.75, 0])

        cross = mp.core.NeighborQuery(box, points[1:], 2.0).query(points[:1])
        out = cf.compute(
            pairs=cross, values_a=np.array([2.0]), values_b=np.array([3.0, 5.0])
        )
        np.testing.assert_array_equal(out.bin_counts, [1, 0, 1, 0])
        np.testing.assert_array_equal(out.correlation, [6, 0, 10, 0])

    def test_local_density(self, points, table):
        out = mc.LocalDensity(2.0).compute(pairs=table)
        assert out.density.shape == (len(points),)

    def test_gaussian_density(self, box, points):
        out = mc.GaussianDensity((4, 4, 4), 0.5).compute(positions=points, simbox=box)
        assert out.density.shape == (4, 4, 4)
        assert isinstance(out.grid, mc.RegularGrid)
        floor = mc.GaussianDensity((4, 4, 4), 0.5, reach="floor")
        assert dict(floor.tunables())["reach"] == "floor"

    def test_sphere_voxelization(self, box, points):
        out = mc.SphereVoxelization((4, 4, 4), 1.0).compute(
            positions=points, simbox=box
        )
        assert out.voxels.shape == (4, 4, 4)
        assert out.voxels.dtype == np.uint8

    def test_spatial_distribution(self, points):
        grid = mc.RegularGrid.centered([4.0, 4.0, 4.0], [4, 4, 4])
        template = points[:3] - points[:3].mean(axis=0)
        out = mc.SpatialDistribution(grid).compute(
            positions=[points, points],
            reference=[[0, 1, 2], [0, 1, 2]],
            template=[template, template],
            target=[[3, 4, 5], [3, 4, 5]],
        )
        assert isinstance(out, mc.SpatialDistributionResult)
        assert out.counts.shape == (4, 4, 4)
        assert out.n_frames == 2
        assert out.g_sdf is None

    def test_frames_lists_must_agree_in_length(self, points):
        grid = mc.RegularGrid.centered([4.0, 4.0, 4.0], [4, 4, 4])
        with pytest.raises(ValueError, match="reference"):
            mc.SpatialDistribution(grid).compute(
                positions=[points, points],
                reference=[[0, 1, 2]],
                template=[points[:3], points[:3]],
                target=[[3], [3]],
            )


class TestDistribution:
    def test_on_an_axis(self, points):
        df = mc.DistributionFunction("distance", axis=mc.Axis(0.0, 5.0, 10))
        out = df.compute(positions=[points], tuples=[[[0, 1], [1, 2]]])
        assert isinstance(out, mc.DistributionResult)
        assert out.density.shape == (10,)
        assert isinstance(out.histogram, mc.Histogram)
        assert out.n_frames == 1

    def test_over_the_natural_range(self, box, points):
        df = mc.DistributionFunction("angle", n_bins=6)
        out = df.compute(positions=[points], simbox=[box], tuples=[[[0, 1, 2]]])
        assert out.density.shape == (6,)

    @pytest.mark.parametrize(
        "kwargs", [{}, {"axis": mc.Axis(0.0, 1.0, 2), "n_bins": 4}]
    )
    def test_exactly_one_constructor_form(self, kwargs):
        with pytest.raises(ValueError, match="exactly one"):
            mc.DistributionFunction("distance", **kwargs)

    def test_combined(self, points):
        cd = mc.CombinedDistribution(
            ["distance", "angle"], [mc.Axis(0.0, 5.0, 5), mc.Axis(0.0, np.pi, 6)]
        )
        out = cd.compute(positions=[points], tuples=[[[[0, 1]], [[0, 1, 2]]]])
        assert isinstance(out, mc.CombinedDistributionResult)
        assert out.density.shape == (5, 6)
        assert isinstance(out.marginal(1), mc.DistributionResult)
        assert out.free_energy(300.0).shape == (5, 6)
        assert dict(cd.tunables()) == {"sin_weight": None}

    def test_combined_takes_two_or_three_observables(self):
        with pytest.raises(ValueError, match="only 2-D and 3-D"):
            mc.CombinedDistribution(["distance"], [mc.Axis(0.0, 1.0, 2)])


class TestDiffraction:
    def test_debye(self, points):
        out = mc.StaticStructureFactorDebye([1.0, 2.0]).compute(positions=points)
        assert out.sk.shape == (2,)
        assert out.n_particles == len(points)

    def test_debye_minimum_images(self):
        positions = np.array([[-3.5, 0.0, 0.0], [3.5, 0.0, 0.0]])[::-1]
        debye = mp.compute.StaticStructureFactorDebye([0, 1], sinc_tolerance=0)
        raw = debye.compute(positions=positions).sk
        assert raw[0] == 2
        assert raw[1] == pytest.approx(1 + np.sin(7) / 7, rel=1e-10)
        free = mp.Box.cube(8, pbc=[False] * 3)
        np.testing.assert_array_equal(
            debye.compute(positions=positions, simbox=free).sk, raw
        )
        wrapped = debye.compute(positions=positions, simbox=mp.Box.cube(8)).sk
        assert wrapped[0] == 2
        assert wrapped[1] == pytest.approx(1 + np.sin(1), rel=1e-10)
        with pytest.raises(TypeError):
            debye.compute(positions=positions, simbox=8)

    def test_scattering_requires_particles(self, box):
        for estimator in (
            mp.compute.StaticStructureFactorDebye([0]),
            mp.compute.StaticStructureFactorDirect(k_vecs=[[0, 0, 0]]),
            mp.compute.StaticStructureFactorDirect(k_max=0.5, n_bins=1),
        ):
            with pytest.raises(ValueError, match="empty input"):
                estimator.compute(positions=np.empty((0, 3)), simbox=box)
            with pytest.raises(ValueError, match="bad shape"):
                estimator.compute(positions=np.empty((0, 2)), simbox=box)

    def test_direct_origin(self, box, points):
        iso = mp.compute.StaticStructureFactorDirect(k_max=0.5, n_bins=1)
        assert iso.compute(positions=points, simbox=box).sk[0] == len(points)

    def test_direct_on_explicit_and_isotropic_k(self, box, points):
        explicit = mc.StaticStructureFactorDirect(k_vecs=[[1.0, 0.0, 0.0]])
        assert explicit.compute(positions=points).sk.shape == (1,)
        iso = mc.StaticStructureFactorDirect(k_max=5.0, n_bins=4)
        assert iso.compute(positions=points, simbox=box).sk.shape == (4,)

    @pytest.mark.parametrize(
        "kwargs", [{}, {"k_max": 5.0}, {"k_vecs": [[1.0, 0.0, 0.0]], "n_bins": 4}]
    )
    def test_direct_takes_one_constructor_form(self, kwargs):
        with pytest.raises(ValueError, match="either k_vecs"):
            mc.StaticStructureFactorDirect(**kwargs)

    def test_diffraction_pattern(self, box, points):
        out = mc.DiffractionPattern(16, 0.5).compute(positions=points, simbox=box)
        assert out.diffraction.shape == (16, 16)


class TestDynamics:
    def test_pair_presence_feeds_survival(self, table):
        presence = mc.PairPresence(1.5, False).compute(frames=[table, table, table])
        assert isinstance(presence, mc.Presence)
        assert presence.values.shape[0] == 3
        assert presence.pairs.shape == (presence.values.shape[1], 2)
        curve = mc.Survival("continuous", 2).compute(presence=presence.values, dt=1.0)
        assert isinstance(curve, mc.TimeCorrelation)
        assert curve.n_lags == 3

    def test_van_hove(self, box, points):
        trajectory = np.stack([points, points + 0.1, points + 0.2])
        out = mc.VanHove(mc.Axis(0.0, 3.0, 6), [1]).compute(
            positions=trajectory, boxes=[box, box, box]
        )
        assert isinstance(out, mc.VanHoveResult)
        assert out.g_self.shape == (1, 6)
        assert (
            dict(mc.VanHove(mc.Axis(0.0, 3.0, 6), [1], origins="first").tunables())[
                "origins"
            ]
            == "first"
        )
        closed = mc.VanHove(mc.Axis(0.0, 3.0, 6), [1], upper_edge="closed")
        assert dict(closed.tunables())["upper_edge"] == "closed"


class TestHBonds:
    def test_bonds_presence_and_survival(self, box):
        frame = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.8, 0.0, 0.0]])
        positions = np.stack([frame, frame])
        table = mp.core.NeighborQuery(box, frame[[2]], 3.5).query(frame[[0]])
        out = mc.HBonds().compute(
            positions=positions, donors=[(0, 1)], acceptors=[2], pairs=[table, table]
        )
        assert isinstance(out, mc.HBondsResult)
        assert list(out.counts) == [1, 1]
        bond = out.per_frame[0][0]
        assert isinstance(bond, mc.HBond)
        assert (bond.donor, bond.hydrogen, bond.acceptor) == (0, 1, 2)
        assert out.components(0).shape == (3,)
        presence = out.presence()
        assert isinstance(presence, mc.Presence)
        curve = mc.Survival("intermittent", 1).compute(presence=presence.values, dt=1.0)
        assert curve.n_lags == 2

    def test_criterion_fields_override_the_core_default(self):
        default = dict(mc.HBonds().tunables())
        tuned = dict(mc.HBonds(dist_kind="hydrogen_acceptor").tunables())
        assert tuned["dist_kind"] == "hydrogen_acceptor"
        assert tuned["dist_cutoff"] == default["dist_cutoff"]
        with pytest.raises(ValueError, match="HBondDistanceKind"):
            mc.HBonds(dist_kind="nope")


def test_density_trace():
    out = mp.compute.MassDensity().compute(
        masses=np.array([602.214076]), volumes=np.array([1.0, 2.0])
    )
    np.testing.assert_allclose(out.density, [1, 0.5])
