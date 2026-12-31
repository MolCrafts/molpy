"""Charge density, padding and electronic moment conventions at the binding."""

import numpy as np
import pytest

import molpy as mp


def test_shell_rows_preserve_ordinal_padding_and_charge():
    rows = np.array([[0, 1.9, 8.0], [0, 5.6, 2.0], [1, 1.25, 1.5]])
    shells = mp.ff.charge.SlaterShells.from_rows(2, rows, slots=3)
    rows[:] = -1.0
    np.testing.assert_array_equal(shells.counts, [2, 1])
    np.testing.assert_allclose(shells.populations, [[1.9, 5.6, 0.0], [1.25, 0.0, 0.0]])
    np.testing.assert_allclose(
        shells.inverse_widths, [[8.0, 2.0, 1.0], [1.5, 1.0, 1.0]]
    )
    shells.populations[0, 0] = 0.0
    np.testing.assert_allclose(shells.charges(np.array([8.0, 1.0])), [0.5, -0.25])


def test_core_charges_recover_the_point_source_before_screening():
    shells = mp.ff.charge.SlaterShells(
        np.array([[2.0, 6.5], [0.75, 0.0]]), np.ones((2, 2))
    )
    q = np.array([0.25, -0.5])
    np.testing.assert_array_equal(shells.core_charges(q[::-1]), [8.0, 1.0])
    for bad in (q[:1], np.array([np.inf, 1.0])):
        with pytest.raises(ValueError):
            shells.core_charges(bad)


def test_charge_balance_checks_both_total_and_local_population():
    shell = mp.ff.charge.SlaterShells(
        np.array([[2.0, 6.5], [0.75, 0.0], [0.75, 0.0]]), np.ones((3, 2))
    )
    core = np.array([8.0, 1.0, 1.0])
    q = np.array([0.25, 0.0, 0.25, 0.0, -0.5])[::-2]
    assert shell.charge_balance(core, q) == (0.0, 0.0)
    assert shell.charge_balance(core, q + [0.125, -0.125, 0.0]) == (0.0, 0.125)
    assert shell.charge_balance(core, q + 0.25) == (0.75, 0.25)
    for bad in (q[:-1], np.full(3, np.inf), np.full(3, np.nan)):
        with pytest.raises(ValueError):
            shell.charge_balance(core, bad)
        with pytest.raises(ValueError):
            shell.charge_balance(bad, q)


def test_valence_keeps_charge_and_reverses_only_the_occupied_prefix():
    pop = np.array([[2.0, 8.0, 5.25, 0.0], [0.75, 0.0, 0.0, 0.0]])
    widths = np.array([[32.0, 8.0, 2.75, 0.5], [3.25, 7.0, 7.0, 7.0]])
    full = mp.ff.charge.SlaterShells(pop[::-1], widths[::-1])
    core = np.array([15.0, 1.0])[::-1]
    p, k = full.valence_first()
    np.testing.assert_array_equal(p, [[0.75, 0.0, 0.0], [5.25, 8.0, 2.0]])
    np.testing.assert_array_equal(k, [[3.25, 3.25, 3.25], [2.75, 8.0, 32.0]])
    effective, outer = full.valence(core)
    np.testing.assert_array_equal(effective, [1.0, 5.0])
    np.testing.assert_array_equal(outer.populations[:, 0], p[:, 0])
    np.testing.assert_array_equal(outer.inverse_widths[:, 0], k[:, 0])
    np.testing.assert_array_equal(outer.charges(effective), full.charges(core))
    # Both half steps round to the even grid index.
    _, snapped = full.valence(core, step=0.5)
    np.testing.assert_array_equal(snapped.inverse_widths, [[3.0], [3.0]])
    p[:] = k[:] = 0.0
    np.testing.assert_array_equal(full.populations, pop[::-1])
    np.testing.assert_array_equal(full.inverse_widths, widths[::-1])
    np.testing.assert_array_equal(full.counts, [4, 4])


@pytest.mark.parametrize("pop", [[0.0, 0.0], [0.0, 1.0], [0.5, 0.0, 0.5]])
def test_valence_rejects_missing_or_noncontiguous_occupation(pop):
    a = np.array([pop])
    shells = mp.ff.charge.SlaterShells(a, np.ones_like(a))
    with pytest.raises(ValueError, match="occupied"):
        shells.valence_first()
    with pytest.raises(ValueError, match="occupied"):
        shells.valence(np.ones(1))


def test_valence_rejects_unsupported_grid_and_core():
    shells = mp.ff.charge.SlaterShells.from_rows(
        1, np.array([[0.0, 1.5, 8.0], [0.0, 0.75, 0.5]]), slots=4
    )
    for step in (0.0, -1.0, float("nan"), float("inf"), 1.0, 1e-320):
        with pytest.raises(ValueError):
            shells.valence(np.array([2.0]), step=step)
    for core in (np.array([np.nan]), np.array([1.5]), np.ones(2)):
        with pytest.raises(ValueError):
            shells.valence(core)


def test_density_potential_off_axis_signed_and_unsorted_memory():
    grid = mp.ff.charge.EspGrid(
        np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]), np.zeros((1, 3)), coulomb=3.0
    )
    shells = mp.ff.charge.SlaterShells(
        np.array([[0.0, 1.0]])[:, ::-1], np.array([[4.0, 0.5]])[:, ::-1]
    )
    dip = np.array([[0.0, 0.0, -1.0]])[:, ::-1]
    quad = np.diag([-2.0, 1.0, 1.0])[None]
    moments = mp.ff.charge.AtomicMultipoles(dip, quad, electron_density=True)
    np.testing.assert_allclose(moments.dipoles, [[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(moments.quadrupoles, -quad)
    moments.dipoles[0] = 9.0
    core = np.ones(1)
    # k*r = 1, at each probe μ·r/r³ = ±1/4 and r·Θ·r/r⁵ = 1/4.
    np.testing.assert_allclose(
        grid.density_potential(core, shells, moments),
        3.0 * (0.75 / np.e + np.array([0.5, 0.0])),
        atol=1e-14,
        rtol=0.0,
    )
    with pytest.raises(ValueError):
        grid.density_potential(np.array([np.nan]), shells, moments)


@pytest.mark.parametrize(
    "rows",
    [
        [[0, 1.0, 1.0]],
        [[0, 0.0, 1.0], [1, -1.0, 1.0]],
        [[1, 1.0, 1.0], [0, 1.0, 1.0]],
        [[0, 1.0, 1.0], [1, 1.0, 0.0]],
        [[0, 1.0, 1.0], [1, 1.0, np.nan]],
        [[0, 1.0, 1.0], [1.5, 1.0, 1.0]],
        [[0, 1.0, 1.0], [1, 1.0, 1.0], [1, 1.0, 2.0]],
    ],
)
def test_invalid_shell_rows_are_rejected(rows):
    with pytest.raises(ValueError):
        mp.ff.charge.SlaterShells.from_rows(2, np.array(rows), slots=1)


def test_shell_and_moment_shapes_and_finiteness():
    with pytest.raises(ValueError):
        mp.ff.charge.SlaterShells(np.ones((3, 1)), np.ones((2, 1)))
    with pytest.raises(ValueError):
        mp.ff.charge.SlaterShells(np.zeros((1, 0)), np.zeros((1, 0)))
    with pytest.raises(ValueError):
        mp.ff.charge.SlaterShells.from_rows(2, np.ones((2, 4)))
    with pytest.raises(ValueError):
        mp.ff.charge.SlaterShells.from_rows(1, np.array([[0.0, 1.0, 1.0]]), slots=2**62)
    with pytest.raises(ValueError):
        mp.ff.charge.AtomicMultipoles(np.zeros((2, 3)), np.zeros((3, 3, 3)))
    with pytest.raises(ValueError):
        mp.ff.charge.AtomicMultipoles(np.zeros((2, 3)), np.zeros((2, 3, 2)))
    with pytest.raises(ValueError):
        mp.ff.charge.AtomicMultipoles(np.zeros((2, 3)), np.full((2, 3, 3), np.nan))


def test_molecular_dipoles_accept_shared_and_frame_specific_values():
    total = mp.ff.charge.molecular_dipoles
    x = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    q = np.array([2.0, -1.0])
    mu = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 1.0]])
    frames = np.stack((x, x + [3.0, 2.0, 1.0]))
    origin = np.array([[0.0, 0.0, 0.0], [3.0, 2.0, 1.0]])
    np.testing.assert_array_equal(total(x, q, mu), [2.0, -2.0, 1.5])
    np.testing.assert_array_equal(
        total(frames[::-1], q), [[5.0, 0.0, 1.0], [2.0, -2.0, 0.0]]
    )
    np.testing.assert_array_equal(
        total(frames[:, ::-1], q[::-1], mu[::-1], origin=origin),
        [[2.0, -2.0, 1.5], [2.0, -2.0, 1.5]],
    )
    np.testing.assert_array_equal(
        total(x, np.stack((q, -q)), np.stack((mu, -mu)), origin=origin[0]),
        [[2.0, -2.0, 1.5], [-2.0, 2.0, -1.5]],
    )
    assert total(x[None], q).shape == (1, 3)
    assert total(x, q[None]).dtype == np.float64


def test_molecular_dipoles_do_not_broadcast_atoms_or_discard_invalid_frames():
    total = mp.ff.charge.molecular_dipoles
    x = np.ones((2, 4, 3))
    q = np.ones((2, 4))
    for args in (
        (x[:, :0], q[:, :0]),
        (x[:0], q),
        (x[:, :, :2], q),
        (x, q[:, :1]),
        (x, q[:, :, None]),
        (x, np.ones((3, 4))),
        (x, q, x[:, :1]),
        (x, q, np.full_like(x, np.nan)),
        (x, np.full_like(q, np.inf)),
        (x, np.full_like(q, np.finfo(float).max)),
    ):
        with pytest.raises(ValueError):
            total(*args)
    with pytest.raises(ValueError):
        total(x, q, origin=np.zeros((2, 1)))
    with pytest.raises(ValueError):
        total(x, q, origin=np.array([np.nan, 0.0, 0.0]))


def test_molecular_moments_include_translated_site_dipoles_and_origin():
    x = np.array([[2.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    q = np.array([2.0, -1.0])
    mu = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    theta = np.zeros((2, 3, 3))
    theta[1, 1, 1] = 0.75
    theta[1, 2, 2] = -0.75
    total, tensor = mp.ff.charge.molecular_moments(
        x[::-1], q[::-1], mu[::-1], theta[::-1], origin=[1.0, 1.0, 1.0]
    )
    np.testing.assert_array_equal(total, [2, 1, 1])
    np.testing.assert_array_equal(tensor, [[2, 1.5, 0], [1.5, -0.25, 0], [0, 0, -1.75]])
    direct, _ = mp.ff.charge.molecular_moments(x, q)
    np.testing.assert_array_equal(direct, [3, 1, 1])
    for xx, qq, mm, tt in (
        (x, q[:1], mu, theta),
        (x, q, mu[:1], theta),
        (x, q, mu, theta[:, :, :2]),
        (x, np.array([np.inf, 1]), mu, theta),
        (x, q, np.full_like(mu, np.nan), theta),
        (x, q, mu, np.full_like(theta, np.inf)),
        (x[:0], q[:0], mu[:0], theta[:0]),
    ):
        with pytest.raises(ValueError):
            mp.ff.charge.molecular_moments(xx, qq, mm, tt)


def test_quadrupole_residuals_report_trace_and_asymmetry_separately():
    theta = np.zeros((2, 3, 3))
    theta[1, 0, 0] = -2
    theta[0, 1, 2] = 0.125
    moments = mp.ff.charge.AtomicMultipoles(np.zeros((2, 3)), theta)
    assert moments.quadrupole_residuals() == (2.0, 0.125)
