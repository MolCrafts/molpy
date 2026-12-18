"""Physical units, constraints and input checks on the electrostatic grid."""

import numpy as np
import pytest

import molpy as mp


def test_point_multipoles_without_shells_use_net_site_charges():
    grid = mp.ff.charge.EspGrid(
        np.array([[2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]), np.zeros((1, 3)), coulomb=2.0
    )
    moments = mp.ff.charge.AtomicMultipoles(
        np.array([[1.0, 0.0, 0.0]]), np.diag([2.0, -1.0, -1.0])[None]
    )
    np.testing.assert_allclose(
        grid.density_potential(np.array([0.25]), None, moments), [1.25, 0.0]
    )
    with pytest.raises(ValueError):
        grid.density_potential(np.array([1.0, 0.0]), None, moments)


def test_charge_design_dipole_sign_and_net_charge():
    sites = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    probes = np.array([[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [2.0, 0.0, 0.0]])
    grid = mp.ff.charge.EspGrid(probes[::-1], sites, coulomb=2.0)
    np.testing.assert_allclose(grid.charge_design[0], [1.0, 2.0])
    dipoles = np.array([[1.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
    v = grid.potential(np.array([0.5, -1.0]), dipoles)
    assert v[0] == pytest.approx(-1.0)
    assert v[2] == pytest.approx(0.5 - 2.0 / np.sqrt(5.0) - 8.0 / 5.0**1.5)
    v = grid.potential(np.array([0.5, -1.0]))
    got = grid.fit_charges(v, [0, 1], -0.5)
    np.testing.assert_allclose(got, [0.5, -1.0], atol=1e-14, rtol=0.0)
    grid.charge_design[0] = 0.0
    np.testing.assert_allclose(grid.charge_design[0], [1.0, 2.0])


def test_site_potential_and_field_include_slater_and_tensor_terms():
    grid = mp.ff.charge.EspGrid(np.array([[2.0, 0, 0]]), np.zeros((1, 3)), coulomb=2.0)
    moments = mp.ff.charge.AtomicMultipoles(
        np.array([[1.0, 2, 0]]),
        np.array([[[2.0, 1.5, 0], [1.5, -1, 0], [0, 0, -1]]]),
    )
    core = np.array([2.0])
    v, e = grid.site_potential_field(core, moments=moments)
    np.testing.assert_allclose(v, [[3]])
    np.testing.assert_allclose(e, [[[2.25, -0.875, 0]]])
    shells = mp.ff.charge.SlaterShells(np.ones((1, 1)), np.array([[0.5]]))
    v, e = grid.site_potential_field(core, shells=shells, moments=moments)
    np.testing.assert_allclose(v, [[2 + 1.5 / np.e]])
    np.testing.assert_allclose(e, [[[1.75 + 1.25 / np.e, -0.875, 0]]])
    for bad in (np.ones(2), np.array([np.nan])):
        with pytest.raises(ValueError):
            grid.site_potential_field(bad)


def test_site_potential_and_field_keep_probe_and_site_order():
    probes = np.array([[3.0, 0, 0], [-1.0, 0, 0]])
    sites = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    grid = mp.ff.charge.EspGrid(probes[::-1], sites)
    v, e = grid.site_potential_field(np.array([2.0, -1])[::-1])
    np.testing.assert_allclose(v, [[-1, 1], [-1 / 3, 1]])
    np.testing.assert_allclose(e[..., 0], [[1, -0.5], [-1 / 9, 0.5]])
    np.testing.assert_array_equal(e[..., 1:], np.zeros((2, 2, 2)))
    shells = mp.ff.charge.SlaterShells(np.ones((1, 1)), np.ones((1, 1)))
    with pytest.raises(ValueError):
        grid.site_potential_field(np.ones(2), shells=shells)
    moments = mp.ff.charge.AtomicMultipoles(np.zeros((1, 3)), np.zeros((1, 3, 3)))
    with pytest.raises(ValueError):
        grid.site_potential_field(np.ones(2), moments=moments)


def test_symmetry_classes_and_rank_deficiency():
    sites = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    grid = mp.ff.charge.EspGrid(np.array([[3.0, 0.0, 0.0]]), sites)
    # One observation and net charge fix q1=0.4 and q0+q2=0.6.
    q = grid.fit_charges(np.array([0.6]), [0, 1, 2], 1.0)
    np.testing.assert_allclose(q, [0.3, 0.4, 0.3], rtol=0, atol=1e-14)
    np.testing.assert_allclose(
        grid.fit_charges(np.array([0.6]), [0, 1, 0], 1.0), q, atol=1e-14
    )
    tied = grid.fit_charges(np.array([-10.0]), [0, 0, 0], -1.0)
    np.testing.assert_allclose(tied, [-1 / 3] * 3)
    # An uninformative equal-distance probe leaves only the restraint and net charge.
    flat = mp.ff.charge.EspGrid(np.array([[1.0, 0.0, 0.0]]), sites)
    prior = np.array([0.5, 0.25, 0.25])
    q = flat.fit_charges(
        np.array([1.0]), np.array([1, 0, 1]), 1.0, prior=prior, restraint=1e-3
    )
    np.testing.assert_allclose(q, [0.375, 0.25, 0.375], rtol=0.0, atol=1e-14)


def test_grid_validates_chemistry_arrays_before_fitting():
    probes = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    sites = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    for bad in (sites, probes[:, :2], probes[:0], np.full((2, 3), np.inf)):
        with pytest.raises(ValueError):
            mp.ff.charge.EspGrid(bad, sites)
    grid = mp.ff.charge.EspGrid(probes, sites)
    with pytest.raises(TypeError):
        mp.ff.charge.EspGrid(probes.astype(np.float32), sites)
    with pytest.raises(ValueError):
        grid.potential(np.ones(2), np.ones((3, 3)))
    for classes in ([0], [0, 2], [1, 1]):
        with pytest.raises(ValueError):
            grid.fit_charges(np.ones(2), classes, 0.0)
    for kw in (
        dict(prior=np.zeros(1)),
        dict(restraint=-1.0),
        dict(rcond=1.0),
        dict(rcond=np.nan),
    ):
        with pytest.raises(ValueError):
            grid.fit_charges(np.ones(2), [0, 1], 0.0, **kw)
    with pytest.raises(ValueError):
        grid.fit_charges(np.array([np.nan, 0.0]), [0, 1], 0.0)


def test_quadratic_reproduces_probe_loss_and_gradient():
    x = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    probes = np.array([[0.0, 1, 0], [2.0, 0, 0], [-1.0, 0, 0]])
    grid = mp.ff.charge.EspGrid(probes, x, coulomb=2.5)
    target = np.array([1.0, 2.0, -0.5])[::-1]
    gram, rhs, constant = grid.charge_quadratic(target)
    q = np.array([0.6, -0.8])
    error = grid.potential(q) - target
    assert q @ gram @ q - 2 * rhs @ q + constant == pytest.approx(np.mean(error**2))
    np.testing.assert_allclose(gram @ q - rhs, grid.charge_design.T @ error / 3)
    for bad in (target[:1], target * np.inf, target * 1e200):
        with pytest.raises(ValueError):
            grid.charge_quadratic(bad)


def test_directional_dipole_quadratic_preserves_residual_and_gradient():
    sites = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    probes = np.array([[2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.5, 2.0, 0.0]])
    grid = mp.ff.charge.EspGrid(probes, sites, coulomb=2.0)
    directions = np.array([[0.0, -2.0, 0.0], [1.0, 0.0, 0.0]])[::-1]
    target = np.array([2.0, 1.0, -1.0])
    g, b, c = grid.dipole_quadratic(target, directions)
    design = np.array([[0.5, 0.0], [-2.0, 0.0], [1.0 / 4.25**1.5, -8.0 / 4.25**1.5]])
    a = np.array([0.1, -0.4])
    residual = design @ a - target
    assert a @ g @ a - 2 * b @ a + c == pytest.approx(np.mean(residual**2))
    np.testing.assert_allclose(g @ a - b, design.T @ residual / len(probes), atol=1e-15)
    for wrong in (directions[:1], directions[:, :2], np.full((2, 3), np.inf)):
        with pytest.raises(ValueError):
            grid.dipole_quadratic(target, wrong)
    with pytest.raises(ValueError):
        grid.dipole_quadratic(target[:-1], directions)
